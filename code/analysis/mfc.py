"""Selected publication calculations from 0290_regional_mfc_process_bridge.py."""
from __future__ import annotations
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

import numpy as np

import pandas as pd

YEARS = np.arange(1982, 2023)

WARM_MONTHS = (5, 6, 7, 8, 9)

def area_series(cube: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Stage-018a regional monthly averaging protocol."""
    w = np.where(mask, weights, np.nan)
    valid = np.isfinite(cube) & np.isfinite(w[None])
    numerator = np.nansum(cube * w[None], axis=(1, 2))
    denominator = np.nansum(np.where(valid, w[None], np.nan), axis=(1, 2))
    out = np.full(len(cube), np.nan, dtype=float)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out, valid.sum(axis=(1, 2))

def warm_annual(monthly: np.ndarray, periods: pd.PeriodIndex) -> pd.Series:
    """Exact Stage-018a five-complete-month May--September mean."""
    values: dict[int, float] = {}
    for year in YEARS:
        take = np.asarray([(period.year == year and period.month in WARM_MONTHS) for period in periods])
        subset = monthly[take]
        values[int(year)] = float(np.nanmean(subset)) if np.isfinite(subset).sum() == 5 else np.nan
    return pd.Series(values, dtype=float)

