"""Selected publication calculations from 0586_paper_qc04_r2_recompute.py."""
from __future__ import annotations
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

import numpy as np

import pandas as pd

import xarray as xr

from scipy import stats

YEARS = np.arange(1982, 2023)

WINDOWS = {
    "W0": {"pre": (1982, 1999), "post": (2000, 2022), "excluded": "NONE"},
    "W2": {"pre": (1982, 1997), "post": (2002, 2022), "excluded": "1998;1999;2000;2001"},
}

CORE5 = {
    "PML2.2": "ET_PML2p2",
    "GLASS-A": "ET_GLASS_A",
    "ERA5-Land": "ET_ERA5_Land",
    "BESSv2": "ET_BESSv2",
    "GLEAM4.2a": "ET_GLEAM4p2a",
}

def ols(year: np.ndarray, value: np.ndarray) -> dict[str, float | int]:
    x = np.asarray(year, float)
    y = np.asarray(value, float)
    ok = np.isfinite(x) & np.isfinite(y)
    fit = stats.linregress(x[ok], y[ok])
    return {
        "n": int(ok.sum()), "slope": float(fit.slope), "intercept": float(fit.intercept),
        "stderr": float(fit.stderr), "p_value": float(fit.pvalue), "r": float(fit.rvalue),
    }

def ts_slope(year: np.ndarray, value: np.ndarray) -> dict[str, float | int]:
    x = np.asarray(year, float)
    y = np.asarray(value, float)
    ok = np.isfinite(x) & np.isfinite(y)
    slope, intercept, low, high = stats.theilslopes(y[ok], x[ok], alpha=0.95)
    return {"n": int(ok.sum()), "slope": float(slope), "intercept": float(intercept),
            "slope_low": float(low), "slope_high": float(high)}

def segmented(year: np.ndarray, value: np.ndarray, window: str, estimator: str = "OLS") -> dict:
    cfg = WINDOWS[window]
    func = ols if estimator == "OLS" else ts_slope
    y = np.asarray(year, int)
    v = np.asarray(value, float)
    pre = (y >= cfg["pre"][0]) & (y <= cfg["pre"][1])
    post = (y >= cfg["post"][0]) & (y <= cfg["post"][1])
    a = func(y[pre], v[pre]); b = func(y[post], v[post])
    return {
        "pre_start": cfg["pre"][0], "pre_end": cfg["pre"][1],
        "post_start": cfg["post"][0], "post_end": cfg["post"][1],
        "excluded_years": cfg["excluded"], "n_pre": a["n"], "n_post": b["n"],
        "pre_slope": a["slope"], "post_slope": b["slope"],
        "delta_slope": b["slope"] - a["slope"],
        "pre_intercept": a["intercept"], "post_intercept": b["intercept"],
    }

def circular_blocks(residual: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    n = len(residual); out: list[float] = []
    while len(out) < n:
        start = int(rng.integers(0, n))
        out.extend(residual[(start + np.arange(block)) % n].tolist())
    return np.asarray(out[:n])

def bootstrap_delta(year: np.ndarray, value: np.ndarray, window: str, estimator: str,
                    n_boot: int = 1000, block: int = 3, seed: int = 20261015) -> tuple[float, float]:
    y = np.asarray(year, int); v = np.asarray(value, float)
    cfg = WINDOWS[window]; rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for start, end, tag in ((cfg["pre"][0], cfg["pre"][1], "pre"),
                            (cfg["post"][0], cfg["post"][1], "post")):
        take = (y >= start) & (y <= end)
        x = y[take].astype(float); z = v[take]
        base = ols(x, z) if estimator == "OLS" else ts_slope(x, z)
        fitted = base["intercept"] + base["slope"] * x
        if tag == "pre":
            pre_x, pre_fit, pre_res = x, fitted, z - fitted
        else:
            post_x, post_fit, post_res = x, fitted, z - fitted
    for _ in range(n_boot):
        pre_y = pre_fit + circular_blocks(pre_res, block, rng)
        post_y = post_fit + circular_blocks(post_res, block, rng)
        f = ols if estimator == "OLS" else ts_slope
        deltas.append(float(f(post_x, post_y)["slope"] - f(pre_x, pre_y)["slope"]))
    return tuple(np.percentile(deltas, [2.5, 97.5]).astype(float))

def slope_map(annual: xr.DataArray, start: int, end: int, min_years: int | None = None) -> xr.DataArray:
    part = annual.sel(year=slice(start, end)).transpose("year", ...)
    x = part.year.values.astype(float)
    values = np.asarray(part.values, float)
    valid = np.isfinite(values)
    n = valid.sum(axis=0)
    xshape = (len(x),) + (1,) * (values.ndim - 1)
    xb = x.reshape(xshape)
    sx = np.where(valid, xb, 0).sum(axis=0)
    sy = np.where(valid, values, 0).sum(axis=0)
    sxx = np.where(valid, xb * xb, 0).sum(axis=0)
    sxy = np.where(valid, xb * values, 0).sum(axis=0)
    den = sxx - sx * sx / np.maximum(n, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        result = (sxy - sx * sy / np.maximum(n, 1)) / den
    required = min_years if min_years is not None else len(x)
    result[(n < required) | (den <= 0)] = np.nan
    dims = part.dims[1:]
    coords = {d: part.coords[d] for d in dims}
    return xr.DataArray(result, coords=coords, dims=dims)

def delta_map(annual: xr.DataArray, window: str = "W2") -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    cfg = WINDOWS[window]
    pre = slope_map(annual, *cfg["pre"])
    post = slope_map(annual, *cfg["post"])
    return pre, post, post - pre

def annual_mjjas(da: xr.DataArray, aggregation: str) -> xr.DataArray:
    x = da.sel(time=slice("1982-01-01", "2022-12-31"))
    x = x.where(x.time.dt.month.isin([5, 6, 7, 8, 9]), drop=True)
    grouped = x.groupby("time.year")
    result = grouped.sum("time", skipna=False) if aggregation == "sum" else grouped.mean("time", skipna=False)
    return result.reindex(year=YEARS)

def weighted_series(field: xr.DataArray, mask: xr.DataArray, area: xr.DataArray) -> np.ndarray:
    field, mask, area = xr.align(field, mask, area, join="exact")
    valid = mask & np.isfinite(field) & np.isfinite(area) & (area > 0)
    num = (field.where(valid) * area.where(valid)).sum(("lat", "lon"), skipna=True)
    den = area.where(valid).sum(("lat", "lon"), skipna=True)
    return np.asarray(num / den, float)

def masks(tp):
    lon2d = xr.broadcast(tp.lat, tp.lon)[1]
    central = tp & (lon2d >= 82) & (lon2d < 90)
    return central

def surface(p_tpmfd,p_chirps,sm_era,sm_sith,vpd,wind,tp,central,area):
    f4_fields = {
        "P_TPMFD": (p_tpmfd, "mm warm-season-1", "TPMFD"),
        "P_CHIRPS": (p_chirps, "mm warm-season-1", "CHIRPS"),
        "SM_ERA5Land_swvl1": (sm_era, "m3 m-3", "ERA5-Land swvl1"),
        "SM_SiTHv2_SM1": (sm_sith, "m3 m-3", "SiTHv2 SM1"),
        "VPD_TPMFD": (vpd, "kPa", "TPMFD-derived VPD"),
        "Wind_TPMFD": (wind, "m s-1", "TPMFD near-surface wind speed"),
    }
    f4_series_rows: list[dict] = []
    for name, (field, unit, product) in f4_fields.items():
        raw = weighted_series(field, central, area)
        anomaly = raw - np.nanmean(raw)
        for year, rv, av in zip(YEARS, raw, anomaly):
            f4_series_rows.append({"variable": name.split("_")[0], "series": name,
                                   "product": product, "year": year, "raw_value": rv,
                                   "anomaly": av, "unit": unit, "series_type": "product"})
    f4_series = pd.DataFrame(f4_series_rows)
    for variable, members, center_name in [
        ("P", ["P_TPMFD", "P_CHIRPS"], "P_equal_weight_anomaly"),
        ("SM", ["SM_ERA5Land_swvl1", "SM_SiTHv2_SM1"], "SM_equal_weight_anomaly"),
    ]:
        pivot = f4_series[f4_series.series.isin(members)].pivot(index="year", columns="series", values="anomaly")
        center = pivot[members].mean(axis=1, skipna=False)
        unit = f4_series[f4_series.series.eq(members[0])].unit.iloc[0]
        extra = pd.DataFrame({"variable": variable, "series": center_name, "product": "equal-weight product-own anomalies",
                              "year": center.index, "raw_value": np.nan, "anomaly": center.values,
                              "unit": unit, "series_type": "center"})
        f4_series = pd.concat([f4_series, extra], ignore_index=True)
    for variable, member, center_name in [("VPD", "VPD_TPMFD", "VPD_single_source"),
                                           ("Wind", "Wind_TPMFD", "Wind_single_source")]:
        extra = f4_series[f4_series.series.eq(member)].copy()
        extra["series"] = center_name; extra["series_type"] = "center"
        f4_series = pd.concat([f4_series, extra], ignore_index=True)
    # F4 maps: strict equal weight requires both products to be finite.
    map_vars: dict[str, xr.DataArray] = {}
    map_audit_rows: list[dict] = []
    for name, (field, unit, product) in f4_fields.items():
        pre, post, delta = delta_map(field, "W2")
        for prefix, arr in (("pre", pre), ("post", post), ("delta", delta)):
            key = f"{name}_{prefix}_slope"
            map_vars[key] = arr.where(tp).astype("float32")
            map_vars[key].attrs.update(units=unit + " yr-1", source_product=product, estimator="OLS")
    for variable, a, b in [("P", "P_TPMFD_delta_slope", "P_CHIRPS_delta_slope"),
                            ("SM", "SM_ERA5Land_swvl1_delta_slope", "SM_SiTHv2_SM1_delta_slope")]:
        left, right = map_vars[a], map_vars[b]
        both = np.isfinite(left) & np.isfinite(right) & tp
        union = (np.isfinite(left) | np.isfinite(right)) & tp
        center = ((left + right) / 2).where(both)
        map_vars[f"{variable}_equal_weight_delta_slope"] = center.astype("float32")
    return f4_series, xr.Dataset(map_vars)

def et_maps(et_ds,tp,central):
    et_maps: dict[str, xr.DataArray] = {}
    for product, var in CORE5.items():
        pre, post, delta = delta_map(et_ds[var], "W2")
        safe = product.replace(".", "p").replace("-", "_")
        et_maps[f"{safe}_pre_slope"] = pre.where(tp).astype("float32")
        et_maps[f"{safe}_post_slope"] = post.where(tp).astype("float32")
        et_maps[f"{safe}_delta_slope"] = delta.where(tp).astype("float32")
    for stat_name in ("pre_slope", "post_slope", "delta_slope"):
        members = [et_maps[f"{p.replace('.', 'p').replace('-', '_')}_{stat_name}"] for p in CORE5]
        et_maps[f"core5_median_{stat_name}"] = xr.concat(members, dim="product").median("product", skipna=True).where(tp).astype("float32")
    et_map_ds = xr.Dataset(et_maps)
    et_map_ds["tp_mask"] = tp.astype("int8"); et_map_ds["central_mask"] = central.astype("int8")
    return et_map_ds
