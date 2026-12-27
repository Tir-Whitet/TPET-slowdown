"""Selected publication calculations from 0471_run_et_robustness_reaudit.py."""
from __future__ import annotations
import xarray as xr
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

import numpy as np

import pandas as pd

YEARS = np.arange(1982, 2023)

MONTHS = (5, 6, 7, 8, 9)

def annual_mjjas(da: xr.DataArray) -> xr.DataArray:
    times = pd.DatetimeIndex(pd.to_datetime(da.time.values))
    use = (times.year >= 1982) & (times.year <= 2022) & np.isin(times.month, MONTHS)
    da = da.isel(time=np.flatnonzero(use))
    count = da.notnull().groupby("time.year").sum("time")
    annual = da.groupby("time.year").sum("time", skipna=True).where(count == 5)
    return annual.reindex(year=YEARS)

def area_mean(da: xr.DataArray, mask: xr.DataArray, area: xr.DataArray) -> tuple[np.ndarray, np.ndarray]:
    values, fractions = [], []
    denominator = float(area.where(mask).sum())
    for field in np.asarray(da.values, float):
        valid = mask.values & np.isfinite(field)
        values.append(float(np.sum(field[valid] * area.values[valid]) / np.sum(area.values[valid])) if valid.any() else np.nan)
        fractions.append(float(np.sum(area.values[valid]) / denominator) if denominator > 0 else np.nan)
    return np.asarray(values), np.asarray(fractions)

