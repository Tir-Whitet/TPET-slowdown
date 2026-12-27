"""Selected publication calculations from 0360_compute_sun2020_metrics_and_associations.py."""
from __future__ import annotations
import xarray as xr
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

import numpy as np

YEARS = np.arange(1982, 2023)

U500_BOX = {"south": 25.0, "north": 40.0, "west": 69.0, "east": 105.0}

def seasonal_field(values: xr.DataArray, year: int, months: tuple[int, ...]) -> xr.DataArray:
    selected = values.sel(time=(values.time.dt.year == year) & values.time.dt.month.isin(months))
    if selected.sizes["time"] != len(months):
        raise RuntimeError(f"{year} has {selected.sizes['time']} months; expected {len(months)}")
    return selected.mean("time")

def u500(u, months=(5,6,7,8,9)):
    u500 = u.sel(level=500, lat=slice(U500_BOX["south"], U500_BOX["north"]),
                 lon=slice(U500_BOX["west"], U500_BOX["east"]))
    lat500 = np.asarray(u500.lat.values, dtype=np.float64)
    cos_weights = np.cos(np.deg2rad(lat500))
    rows = []
    for year in YEARS:
        field500 = np.asarray(seasonal_field(u500, int(year), months).values, dtype=np.float64)
        weighted_u500 = float(np.sum(field500 * cos_weights[:, None]) / (np.sum(cos_weights) * field500.shape[1]))
        rows.append(weighted_u500)
    return np.asarray(rows)
