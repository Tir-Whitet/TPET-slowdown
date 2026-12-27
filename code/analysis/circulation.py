"""Selected publication calculations from 0357_broad_domain_circulation_diagnosis.py."""
from __future__ import annotations
import pandas as pd
import xarray as xr
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

import numpy as np

YEARS = np.arange(1982, 2023)

def normalize(dataset: xr.Dataset) -> xr.Dataset:
    rename = {}
    for old, new in (("valid_time", "time"), ("pressure_level", "level"),
                     ("latitude", "lat"), ("longitude", "lon")):
        if old in dataset.dims or old in dataset.coords:
            rename[old] = new
    dataset = dataset.rename(rename)
    if dataset.lat.values[0] > dataset.lat.values[-1]:
        dataset = dataset.sortby("lat")
    return dataset

def annualize(values: np.ndarray, times: pd.DatetimeIndex) -> np.ndarray:
    """Return level,year,lat,lon annual warm-season equal-weight means."""
    output = np.empty((values.shape[1], len(YEARS), values.shape[2], values.shape[3]), dtype=np.float64)
    for year_index, year in enumerate(YEARS):
        choose = times.year == year
        if int(choose.sum()) != 5:
            raise RuntimeError(f"Year {year} does not contain five warm-season months")
        output[:, year_index] = np.mean(values[choose], axis=0, dtype=np.float64)
    return output

def regress_on_standardized_index(values: np.ndarray, predictor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = predictor.astype(np.float64)
    x = (x - x.mean()) / x.std(ddof=1)
    y = values.astype(np.float64)
    y_centered = y - np.mean(y, axis=1, keepdims=True)
    numerator = np.sum(x[None, :, None, None] * y_centered, axis=1)
    slope = numerator / np.sum(x * x)
    denominator = np.sqrt(np.sum(x * x) * np.sum(y_centered * y_centered, axis=1))
    correlation = np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)
    return slope, correlation


GRAVITY = 9.80665
LEVELS = (500,)

def annual_fields(source):
    """MJJAS only. Input NetCDF must contain u, v and z for 205 months."""
    with xr.open_dataset(source) as raw_dataset:
        raw = normalize(raw_dataset[["u", "v", "z"]]).sel(level=list(LEVELS))
        times = pd.DatetimeIndex(raw.time.values)
        lat = np.asarray(raw.lat.values, dtype=float)
        lon = np.asarray(raw.lon.values, dtype=float)
        if len(times) != 205 or not np.array_equal(raw.level.values.astype(int), np.asarray(LEVELS)):
            raise RuntimeError("Unexpected broad time/level axis after verified input")
        annual_arrays: dict[str, np.ndarray] = {}
        z_conversion_error = 0.0
        for raw_name, output_name in (("u", "u"), ("v", "v"), ("z", "Z")):
            monthly = np.asarray(raw[raw_name].values, dtype=np.float32)
            if raw_name == "z":
                converted = monthly.astype(np.float64) / GRAVITY
                z_conversion_error = float(np.max(np.abs(converted * GRAVITY - monthly.astype(np.float64))))
                monthly = converted
            annual_arrays[output_name] = annualize(monthly, times).astype(np.float32)
            del monthly

    return annual_arrays, lat, lon
