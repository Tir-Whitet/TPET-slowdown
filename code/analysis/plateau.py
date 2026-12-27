"""Selected publication calculations from 0490_stage049_audit_and_materialize.py."""
from __future__ import annotations
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

import numpy as np

import pandas as pd

YEARS = np.arange(1982, 2023)

PRODUCT_VAR = {
    "PML2.2": "ET_PML2p2",
    "GLASS-A": "ET_GLASS_A",
    "ERA5-Land": "ET_ERA5_Land",
    "BESSv2": "ET_BESSv2",
    "GLEAM4.2a": "ET_GLEAM4p2a",
}

def tp_series(mask_da,area_da,annual):
    mask = mask_da.values.astype(bool)
    area = area_da.sel(lat=mask_da.lat, lon=mask_da.lon).values.astype(float)
    weights = np.where(mask, area, np.nan)
    product_values: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    for product, variable in PRODUCT_VAR.items():
        cube = annual[variable].values.astype(float)
        valid = np.isfinite(cube) & np.isfinite(weights[None, :, :])
        numerator = np.nansum(np.where(valid, cube * weights[None, :, :], np.nan), axis=(1, 2))
        denominator = np.nansum(np.where(valid, weights[None, :, :], np.nan), axis=(1, 2))
        values = numerator / denominator
        anomaly = values - np.nanmean(values)
        product_values[product] = anomaly
        for year, raw_value, anom in zip(YEARS, values, anomaly):
            rows.append(
                {
                    "geometry": "TP",
                    "year": year,
                    "product": product,
                    "ET_MJJAS_mm": raw_value,
                    "anomaly": anom,
                    "q25": np.nan,
                    "q75": np.nan,
                    "unit": "mm warm-season-1",
                    "series_type": "product",
                }
            )
    frame = pd.DataFrame(product_values, index=YEARS)
    center = frame.median(axis=1, skipna=True)
    q25 = frame.quantile(0.25, axis=1)
    q75 = frame.quantile(0.75, axis=1)
    for year in YEARS:
        rows.append(
            {
                "geometry": "TP",
                "year": year,
                "product": "Core-five annual median",
                "ET_MJJAS_mm": np.nan,
                "anomaly": center.loc[year],
                "q25": q25.loc[year],
                "q75": q75.loc[year],
                "unit": "mm warm-season-1",
                "series_type": "core5_summary",
            }
        )
    return pd.DataFrame(rows)
