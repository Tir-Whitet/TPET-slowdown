"""Selected publication calculations from 0263_build_finalization_source_tables.py."""
from __future__ import annotations
import xarray as xr
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path
import numpy as np
YEARS=np.arange(1982,2023)

def aggregate_months(da: xr.DataArray, months: tuple[int, ...], aggregation: str) -> xr.DataArray:
    use = da.sel(time=slice("1982-01-01", "2022-12-31"))
    use = use.where(use.time.dt.month.isin(months), drop=True)
    group = use.groupby("time.year")
    out = group.sum("time", skipna=True) if aggregation == "sum" else group.mean("time", skipna=True)
    count = use.notnull().groupby("time.year").sum("time")
    return out.where(count == len(months)).reindex(year=YEARS)

