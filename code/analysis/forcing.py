"""Selected publication calculations from 015_driver_data_completion_and_supply_demand_diagnosis.py."""
from __future__ import annotations
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path
RAW_ROOT = Path(os.environ.get("TPET_INPUT", Path(__file__).resolve().parents[2] / "inputs")).resolve()
AUX_TPMFD = RAW_ROOT / "TPMFD"

import contextlib

import math

import re

import numpy as np

import pandas as pd

import xarray as xr

MAIN_PERIODS = pd.period_range("1982-01", "2022-12", freq="M")

TPMFD_DRIVERS = {
    "prcp": {"group": "P", "label": "Precipitation", "unit": "mm month-1"},
    "temp": {"group": "T2m", "label": "Near-surface air temperature", "unit": "K"},
    "shum": {"group": "q", "label": "Specific humidity", "unit": "kg kg-1"},
    "srad": {"group": "SWD", "label": "Downward shortwave radiation", "unit": "W m-2"},
    "wind": {"group": "wind", "label": "Wind speed", "unit": "m s-1"},
    "pres": {"group": "pressure", "label": "Near-surface air pressure", "unit": "hPa"},
}

@contextlib.contextmanager
def suppress_fd_stderr() -> Any:
    old_fd = os.dup(2)
    null_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null_fd, 2)
        yield
    finally:
        os.dup2(old_fd, 2)
        os.close(old_fd)
        os.close(null_fd)

def normalize_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()

def parse_tpmfd_files(driver_key: str) -> dict[pd.Period, Path]:
    directory = AUX_TPMFD / driver_key
    files: dict[pd.Period, Path] = {}
    for path in directory.glob("*.nc"):
        match = re.search(r"_(\d{6})\.nc$", path.name)
        if match:
            period = pd.Period(f"{match.group(1)[:4]}-{match.group(1)[4:]}", freq="M")
            files[period] = path
    return files

def tpmfd_metadata(path: Path) -> tuple[str, str, np.ndarray, np.ndarray, str, str]:
    with suppress_fd_stderr():
        with xr.open_dataset(path) as ds:
            var_name = list(ds.data_vars)[0]
            da = ds[var_name]
            lat_name = "latitude" if "latitude" in da.dims else "lat"
            lon_name = "longitude" if "longitude" in da.dims else "lon"
            unit = normalize_text(da.attrs.get("units"))
            source_lat = np.asarray(ds[lat_name].values, dtype=float)
            source_lon = np.asarray(ds[lon_name].values, dtype=float)
    return var_name, unit, source_lat, source_lon, lat_name, lon_name

def load_tpmfd_driver(driver_key: str, lon: np.ndarray, lat: np.ndarray, tp_mask: np.ndarray, logger: logging.Logger) -> tuple[np.ndarray, dict[str, Any]]:
    files = parse_tpmfd_files(driver_key)
    availability = {
        "driver_id": driver_key,
        "driver_group": TPMFD_DRIVERS[driver_key]["group"],
        "source": "TPMFD",
        "source_path": str(AUX_TPMFD / driver_key),
        "status": "unavailable",
        "time_start": "",
        "time_end": "",
        "source_unit": "",
        "target_unit": TPMFD_DRIVERS[driver_key]["unit"],
        "n_months": 0,
        "notes": "",
    }
    available_periods = sorted(period for period in files if period in MAIN_PERIODS)
    cube = np.full((len(MAIN_PERIODS), len(lat), len(lon)), np.nan, dtype=np.float32)
    if not available_periods:
        availability["notes"] = "No local TPMFD files found in 1982-2022."
        return cube, availability
    first_path = files[available_periods[0]]
    var_name, source_unit, source_lat, source_lon, lat_name, lon_name = tpmfd_metadata(first_path)
    lat_idx = np.abs(source_lat[:, None] - lat[None, :]).argmin(axis=0)
    lon_idx = np.abs(source_lon[:, None] - lon[None, :]).argmin(axis=0)
    in_extent = (
        (lat[:, None] >= np.nanmin(source_lat))
        & (lat[:, None] <= np.nanmax(source_lat))
        & (lon[None, :] >= np.nanmin(source_lon))
        & (lon[None, :] <= np.nanmax(source_lon))
        & tp_mask
    )
    logger.info("Loading TPMFD %s (%d months)", driver_key, len(available_periods))
    period_pos = {period: idx for idx, period in enumerate(MAIN_PERIODS)}
    for period in available_periods:
        with suppress_fd_stderr():
            with xr.open_dataset(files[period]) as ds:
                arr = np.asarray(ds[var_name].transpose(lat_name, lon_name).values, dtype=float)
        sampled = arr[np.ix_(lat_idx, lon_idx)].astype(np.float32)
        if driver_key == "prcp":
            sampled = sampled * np.float32(period.days_in_month * 24.0)
        sampled[~in_extent] = np.nan
        cube[period_pos[period]] = sampled
    cube[:, ~tp_mask] = np.nan
    availability.update(
        {
            "status": "processed_monthly_025deg",
            "time_start": str(available_periods[0]),
            "time_end": str(available_periods[-1]),
            "source_unit": source_unit,
            "n_months": len(available_periods),
            "notes": "Precipitation converted from mm.hr-1 to mm month-1." if driver_key == "prcp" else "Nearest-sampled to ExpV2 0.25-degree grid.",
        }
    )
    return cube, availability

def derive_vpd_rh(temp_k: np.ndarray, q: np.ndarray, pres_hpa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    temp_c = temp_k - 273.15
    es_hpa = 6.112 * np.exp((17.67 * temp_c) / (temp_c + 243.5))
    e_hpa = (q * pres_hpa) / (0.622 + 0.378 * q)
    rh = np.clip((e_hpa / es_hpa) * 100.0, 0.0, 100.0)
    vpd = np.maximum((es_hpa - e_hpa) / 10.0, 0.0)
    rh[~np.isfinite(rh)] = np.nan
    vpd[~np.isfinite(vpd)] = np.nan
    return rh.astype(np.float32), vpd.astype(np.float32)

