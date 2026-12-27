"""Selected publication calculations from 018a_moisture_transport_and_circulation_diagnosis.py."""
from __future__ import annotations
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

import numpy as np

import xarray as xr

def interpolate_to_reference(da: xr.DataArray, lon: np.ndarray, lat: np.ndarray) -> xr.DataArray:
    rename: dict[str, str] = {}
    if "longitude" in da.dims:
        rename["longitude"] = "lon"
    if "latitude" in da.dims:
        rename["latitude"] = "lat"
    if "valid_time" in da.dims:
        rename["valid_time"] = "time"
    da = da.rename(rename)
    if da.lat.values[0] > da.lat.values[-1]:
        da = da.sortby("lat")
    da = da.sel(time=slice("1982-01-01", "2022-12-31"))
    return da.interp(lon=lon, lat=lat, method="linear")

def moisture_fields(raw_flux, lon, lat):
    with xr.open_dataset(raw_flux) as ds:
        selected = ds[["viwve", "viwvn", "vimdf", "tcwv"]]
        flux = interpolate_to_reference(selected, lon, lat).load()
    qx = np.asarray(flux.viwve.values, dtype=np.float32)
    qy = np.asarray(flux.viwvn.values, dtype=np.float32)
    mfc = -np.asarray(flux.vimdf.values, dtype=np.float32)
    return flux.time.values, qx, qy, mfc
