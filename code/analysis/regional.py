"""Selected publication calculations from finalization_common.py."""
from __future__ import annotations
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

import numpy as np

import pandas as pd

def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return float("nan")
    return float(np.sum(values[valid] * weights[valid]) / np.sum(weights[valid]))

def region_series(cube: np.ndarray, years: np.ndarray, mask: np.ndarray, area: np.ndarray) -> pd.DataFrame:
    total_area = float(area[mask].sum())
    rows = []
    for index, year in enumerate(years):
        valid = mask & np.isfinite(cube[index])
        valid_area = float(area[valid].sum())
        rows.append({
            "year": int(year),
            "value": weighted_mean(cube[index][valid], area[valid]),
            "valid_area_km2": valid_area / 1e6,
            "valid_area_fraction": valid_area / total_area if total_area else np.nan,
            "valid_pixel_count": int(valid.sum()),
        })
    frame = pd.DataFrame(rows)
    mean = frame.value.mean(skipna=True)
    sd = frame.value.std(skipna=True, ddof=1)
    frame["anomaly"] = frame.value - mean
    frame["standardized_anomaly"] = (frame.value - mean) / sd if sd > 0 else np.nan
    return frame

