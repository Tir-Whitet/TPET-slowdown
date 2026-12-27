"""Selected publication calculations from 0241_build_manuscript_reorganization_source_data.py."""
from __future__ import annotations
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

import numpy as np

import pandas as pd

import xarray as xr

WARM_MONTHS = [5, 6, 7, 8, 9]

def finite_weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(valid):
        return np.nan
    return float(np.sum(values[valid] * weights[valid]) / np.sum(weights[valid]))

def context(ETOPO_NC, P_NC, tp, area):
    """Use the legacy ETOPO2 grid and remapped monthly TPMFD totals."""
    records: list[pd.DataFrame] = []
    with xr.open_dataset(ETOPO_NC, decode_cf=False, mask_and_scale=False) as ds:
        etopo_lon = np.asarray(ds["lon"], float)
        etopo_lat = np.asarray(ds["lat"], float)
        ix = np.flatnonzero((etopo_lon >= 70) & (etopo_lon <= 108))[::3]
        iy = np.flatnonzero((etopo_lat >= 24) & (etopo_lat <= 42))[::3]
        elevation = np.asarray(ds["z"].isel(x=ix, y=iy), float)
        ex, ey = np.meshgrid(etopo_lon[ix], etopo_lat[iy])
    records.append(
        pd.DataFrame(
            {
                "record_type": "elevation_background",
                "lon": ex.ravel(),
                "lat": ey.ravel(),
                "elevation_m": elevation.ravel(),
                "display_stride": 3,
                "source": str(ETOPO_NC),
            }
        )
    )
    p_rows = []
    p_monthly_values = []
    with xr.open_dataset(P_NC) as ds:
        for product in ("TPMFD",):
            use = ds[product].sel(time=slice("1982-01-01", "2022-12-31"))
            values = np.asarray(use, float)
            times = pd.DatetimeIndex(use.time.values)
            series = np.array(
                [
                    finite_weighted_mean(values[i][tp], area[tp])
                    for i in range(len(times))
                ]
            )
            climatology = np.array(
                [
                    float(np.nanmean(series[times.month == month]))
                    for month in range(1, 13)
                ]
            )
            p_monthly_values.append(climatology)
            warm_fraction = float(
                climatology[np.array(WARM_MONTHS) - 1].sum() / climatology.sum()
            )
            for month, value in enumerate(climatology, start=1):
                p_rows.append(
                    {
                        "record_type": "monthly_P_product",
                        "variable": "precipitation",
                        "product": product,
                        "month": month,
                        "value_mm_month": value,
                        "n_years": int(np.sum(times.month == month)),
                        "warmseason_fraction": warm_fraction,
                        "source": str(P_NC),
                    }
                )
    records.append(pd.DataFrame(p_rows))
    return pd.concat(records,ignore_index=True)
