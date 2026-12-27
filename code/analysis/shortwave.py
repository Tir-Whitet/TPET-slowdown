"""Selected publication calculations from 0608_paper_qc04_r3_prepare_f4_swd.py."""
from __future__ import annotations
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

import numpy as np

import xarray as xr

from scipy import stats

YEARS = np.arange(1982, 2023)

def annual_mjjas(da: xr.DataArray) -> xr.DataArray:
    selected = da.sel(time=slice("1982-01-01", "2022-12-31"))
    selected = selected.where(selected.time.dt.month.isin([5, 6, 7, 8, 9]), drop=True)
    annual = selected.groupby("time.year").mean("time", skipna=False).reindex(year=YEARS)
    if annual.sizes["year"] != 41:
        raise AssertionError("SWD annual support is not 1982-2022")
    return annual

def weighted_series(field: xr.DataArray, mask: xr.DataArray, area: xr.DataArray) -> np.ndarray:
    field, mask, area = xr.align(field, mask, area, join="exact")
    valid = mask & np.isfinite(field) & np.isfinite(area) & (area > 0)
    numerator = (field.where(valid) * area.where(valid)).sum(("lat", "lon"), skipna=True)
    denominator = area.where(valid).sum(("lat", "lon"), skipna=True)
    result = np.asarray(numerator / denominator, dtype=float)
    if not np.isfinite(result).all():
        raise AssertionError("Central SWD series contains missing years")
    return result

def regression(year: np.ndarray, value: np.ndarray, start: int, end: int) -> dict[str, float | int]:
    take = (year >= start) & (year <= end) & np.isfinite(value)
    fit = stats.linregress(year[take], value[take])
    return {"n": int(take.sum()), "slope": float(fit.slope), "intercept": float(fit.intercept)}

def slope_map(annual: xr.DataArray, start: int, end: int) -> xr.DataArray:
    part = annual.sel(year=slice(start, end)).transpose("year", "lat", "lon")
    x = part.year.values.astype(float)
    values = np.asarray(part.values, dtype=float)
    valid = np.isfinite(values)
    n = valid.sum(axis=0)
    xb = x[:, None, None]
    sx = np.where(valid, xb, 0).sum(axis=0)
    sy = np.where(valid, values, 0).sum(axis=0)
    sxx = np.where(valid, xb * xb, 0).sum(axis=0)
    sxy = np.where(valid, xb * values, 0).sum(axis=0)
    denominator = sxx - sx * sx / np.maximum(n, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        result = (sxy - sx * sy / np.maximum(n, 1)) / denominator
    result[(n < len(x)) | (denominator <= 0)] = np.nan
    return xr.DataArray(result, dims=("lat", "lon"), coords={"lat": part.lat, "lon": part.lon})

def swd(annual,area,central,tp):
    raw = weighted_series(annual, central, area)
    anomaly = raw - np.mean(raw)
    pre_map = slope_map(annual, 1982, 1997).where(tp)
    post_map = slope_map(annual, 2002, 2022).where(tp)
    delta_map = (post_map - pre_map).where(tp)
    return raw, anomaly, delta_map
