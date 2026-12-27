"""Selected publication calculations from 0480_stage048_audit_and_materialize.py."""
from __future__ import annotations
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

import numpy as np

import pandas as pd

import xarray as xr

CORE5 = ("PML2.2", "GLASS-A", "ERA5-Land", "BESSv2", "GLEAM4.2a")

def first_var(ds: xr.Dataset, preferred: tuple[str, ...] = ()) -> xr.DataArray:
    for name in preferred:
        if name in ds.data_vars:
            return ds[name]
    if not ds.data_vars:
        raise ValueError("Dataset contains no data variables")
    return ds[next(iter(ds.data_vars))]

def load_monthly_et(path: Path, mask: xr.DataArray, area: xr.DataArray) -> xr.DataArray:
    ds = xr.open_dataset(path)
    da = first_var(ds, ("ET", "et", "evapotranspiration"))
    da = da.sel(time=slice("1982-01-01", "2022-12-31"))
    da, mask2, area2 = xr.align(da, mask, area, join="inner")
    weights = area2.where(mask2.astype(bool))
    numerator = (da * weights).sum(("lat", "lon"), skipna=True)
    denominator = weights.where(da.notnull()).sum(("lat", "lon"), skipna=True)
    result = (numerator / denominator).load()
    ds.close()
    return result

def core_monthly(coverage,mask,area):
    rows: list[dict] = []
    arrays = []
    for product in CORE5:
        path = Path(coverage.loc[product, "processed_file"])
        annual = load_monthly_et(path, mask, area)
        monthly = annual.groupby("time.month").mean("time", skipna=True)
        values = monthly.values.astype(float)
        warm_fraction = float(np.nansum(values[4:9]) / np.nansum(values))
        arrays.append(values)
        for month, value in enumerate(values, 1):
            rows.append({"series_type": "product", "product": product, "month": month, "value_mm_month": value, "warmseason_fraction": warm_fraction})
    stack = np.stack(arrays)
    center = np.nanmedian(stack, axis=0)
    q25 = np.nanpercentile(stack, 25, axis=0)
    q75 = np.nanpercentile(stack, 75, axis=0)
    for month in range(1, 13):
        rows.append({"series_type": "core5_summary", "product": "Core-five median", "month": month, "value_mm_month": center[month - 1], "q25": q25[month - 1], "q75": q75[month - 1], "warmseason_fraction": float(np.nansum(center[4:9]) / np.nansum(center))})
    return pd.DataFrame(rows)

def regional_anomalies(regional):
    regional = regional[(regional.series_type == "individual_product") & regional.product_or_center.isin(CORE5)].copy()
    regional["anomaly"] = regional.groupby(["region", "product_or_center"])["ET_MJJAS_mm"].transform(lambda s: s - s.mean())
    summaries = []
    for (region, year), group in regional[regional.product_or_center.isin(CORE5)].groupby(["region", "year"]):
        values = group.anomaly.to_numpy(float)
        summaries.append({"region": region, "year": int(year), "product_or_center": "Core-five median", "anomaly": float(np.nanmedian(values)), "q25": float(np.nanpercentile(values, 25)), "q75": float(np.nanpercentile(values, 75)), "series_type": "core5_summary", "member_count": int(np.isfinite(values).sum())})
    regional["series_type"] = "product"
    regional = pd.concat([regional, pd.DataFrame(summaries)], ignore_index=True, sort=False)
    return regional
