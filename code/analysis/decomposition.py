"""Selected publication calculations from 0351_qvn_decomposition_500hpa.py."""
from __future__ import annotations
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path
RAW_ROOT = Path(os.environ.get("TPET_INPUT", Path(__file__).resolve().parents[2] / "inputs")).resolve()
RAW_PL = RAW_ROOT / "ERA5_PressureLevels_1976-2025Aux.nc"
RAW_SP = RAW_ROOT / "ERA5_SingleLevel_1976-2025Aux3.nc"

from contextlib import contextmanager

import numpy as np

import pandas as pd

import xarray as xr

LEVEL = 500

YEARS = np.arange(1982, 2023)

MONTHS = (5, 6, 7, 8, 9)

TERMS = ("actual_anomaly", "dynamic", "moisture_state", "interaction")

UNIT = "kg kg-1 m s-1"

@contextmanager
def suppress_fd_stderr():
    saved = os.dup(2)
    try:
        with open(os.devnull, "w") as null:
            os.dup2(null.fileno(), 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)

def normalize(obj: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
    rename = {}
    for old, new in (("valid_time", "time"), ("latitude", "lat"), ("longitude", "lon")):
        if old in obj.dims or old in obj.coords:
            rename[old] = new
    obj = obj.rename(rename)
    if obj.lat.values[0] > obj.lat.values[-1]:
        obj = obj.sortby("lat")
    return obj

def load_fields(ref_lat: np.ndarray, ref_lon: np.ndarray) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with suppress_fd_stderr(), xr.open_dataset(RAW_PL) as ds:
        selected = normalize(ds[["q", "u", "v"]].sel(pressure_level=LEVEL))
        selected = selected.sel(time=slice("1982-01-01", "2022-12-31"))
        selected = selected.interp(lon=ref_lon, lat=ref_lat, method="linear").load()
    with suppress_fd_stderr(), xr.open_dataset(RAW_SP) as ds:
        sp = normalize(ds["sp"]).sel(time=slice("1982-01-01", "2022-12-31"))
        sp = sp.interp(lon=ref_lon, lat=ref_lat, method="linear").load()
    times = pd.DatetimeIndex(selected.time.values)
    if not times.equals(pd.DatetimeIndex(sp.time.values)):
        raise RuntimeError("Pressure-level and surface-pressure monthly axes differ")
    expected = pd.period_range("1982-01", "2022-12", freq="M")
    if len(times) != 492 or len(expected.difference(pd.PeriodIndex(times, freq="M"))):
        raise RuntimeError("Inputs are not complete monthly 1982-2022")
    above = np.asarray(sp.values, dtype=np.float64) >= LEVEL * 100.0
    q = np.where(above, np.asarray(selected.q.values, dtype=np.float64), np.nan)
    u = np.where(above, np.asarray(selected.u.values, dtype=np.float64), np.nan)
    v = np.where(above, np.asarray(selected.v.values, dtype=np.float64), np.nan)
    return times, q, u, v, above

def build_face_annual(
    faces: pd.DataFrame,
    times: pd.DatetimeIndex,
    q: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    above: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, float | int | bool]]:
    warm = np.isin(times.month, MONTHS)
    wt = times[warm]
    q, u, v, above = q[warm], u[warm], v[warm], above[warm]
    ii = faces.inside_i.to_numpy(int)
    ij = faces.inside_j.to_numpy(int)
    oi = faces.outside_i.to_numpy(int)
    oj = faces.outside_j.to_numpy(int)
    face_valid = above[:, ii, ij] & above[:, oi, oj]
    if not face_valid.all():
        raise RuntimeError("At least one locked face is below 500 hPa in a warm-season month")
    q_face_monthly = 0.5 * (q[:, ii, ij] + q[:, oi, oj])
    u_face_monthly = 0.5 * (u[:, ii, ij] + u[:, oi, oj])
    v_face_monthly = 0.5 * (v[:, ii, ij] + v[:, oi, oj])
    nx = faces.normal_x.to_numpy(float)[None, :]
    ny = faces.normal_y.to_numpy(float)[None, :]
    vn_face_monthly = -(u_face_monthly * nx + v_face_monthly * ny)

    q_annual = np.empty((len(YEARS), len(faces)), dtype=np.float64)
    vn_annual = np.empty_like(q_annual)
    month_counts = []
    for index, year in enumerate(YEARS):
        choose = wt.year == year
        month_counts.append(int(choose.sum()))
        q_annual[index] = q_face_monthly[choose].mean(axis=0)
        vn_annual[index] = vn_face_monthly[choose].mean(axis=0)
    q_bar = q_annual.mean(axis=0)
    vn_bar = vn_annual.mean(axis=0)
    q_prime = q_annual - q_bar[None, :]
    vn_prime = vn_annual - vn_bar[None, :]
    proxy = q_annual * vn_annual
    baseline = q_bar * vn_bar
    actual = proxy - baseline[None, :]
    dynamic = q_bar[None, :] * vn_prime
    moisture = vn_bar[None, :] * q_prime
    interaction = q_prime * vn_prime
    residual = actual - dynamic - moisture - interaction

    records = []
    for yi, year in enumerate(YEARS):
        for fi, row in faces.reset_index(drop=True).iterrows():
            records.append({
                "year": int(year),
                "pressure_level_hpa": LEVEL,
                "face_id": int(row.face_id),
                "macro_boundary": row.macro_boundary,
                "order_index": int(row.order_index),
                "along_distance_midpoint_km": float(row.along_distance_midpoint_km),
                "length_m": float(row.length_m),
                "normal_x": float(row.normal_x),
                "normal_y": float(row.normal_y),
                "q_warm_mean": q_annual[yi, fi],
                "vn_in_warm_mean": vn_annual[yi, fi],
                "qvn_proxy": proxy[yi, fi],
                "climatological_q_bar": q_bar[fi],
                "climatological_vn_in_bar": vn_bar[fi],
                "climatological_baseline_qbar_vbar": baseline[fi],
                "actual_anomaly": actual[yi, fi],
                "dynamic": dynamic[yi, fi],
                "moisture_state": moisture[yi, fi],
                "interaction": interaction[yi, fi],
                "reconstruction_residual": residual[yi, fi],
                "warm_month_count": month_counts[yi],
                "valid_warm_month_count": month_counts[yi],
                "unit_q": "kg kg-1",
                "unit_vn": "m s-1",
                "unit_proxy_and_terms": UNIT,
                "sign_convention": "Vn_in=-(u*nx+v*ny); positive points into Central",
            })
    diagnostics = {
        "warm_month_count": int(len(wt)),
        "minimum_face_month_valid": int(face_valid.sum(axis=0).min()),
        "maximum_abs_face_reconstruction_residual": float(np.max(np.abs(residual))),
        "minimum_months_per_year": int(min(month_counts)),
        "maximum_months_per_year": int(max(month_counts)),
        "all_values_finite": bool(np.isfinite(proxy).all()),
        "direct_vn_formula_check_max_abs": float(np.max(np.abs(vn_face_monthly + u_face_monthly * nx + v_face_monthly * ny))),
    }
    return pd.DataFrame(records), diagnostics

def aggregate_macro(face_annual: pd.DataFrame) -> pd.DataFrame:
    records = []
    columns = ["q_warm_mean", "vn_in_warm_mean", "qvn_proxy", "climatological_baseline_qbar_vbar", *TERMS, "reconstruction_residual"]
    for (macro, year), block in face_annual.groupby(["macro_boundary", "year"], sort=False):
        weights = block.length_m.to_numpy(float)
        weights = weights / weights.sum()
        record = {
            "year": int(year),
            "pressure_level_hpa": LEVEL,
            "macro_boundary": macro,
            "boundary_role": "primary" if macro in ("East", "South") else ("secondary" if macro == "North" else "not_interpreted"),
            "face_count": len(block),
            "fixed_valid_face_count": len(block),
            "total_length_km": float(block.length_m.sum() / 1000.0),
            "aggregation": "face-first fixed-support face-length-weighted mean",
            "unit_proxy_and_terms": UNIT,
        }
        for column in columns:
            record[column] = float(np.dot(weights, block[column].to_numpy(float)))
        records.append(record)
    return pd.DataFrame(records).sort_values(["macro_boundary", "year"]).reset_index(drop=True)

