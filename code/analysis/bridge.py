"""Selected publication calculations from 0370_compute_jetstrength_u500_east_bridge.py."""
from __future__ import annotations
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

import numpy as np

import pandas as pd

YEARS = np.arange(1982, 2023)

def zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return (values - values.mean()) / values.std(ddof=1)

def centered_nine_year(values: np.ndarray) -> np.ndarray:
    return pd.Series(zscore(values), index=YEARS).rolling(9, center=True, min_periods=9).mean().to_numpy()

