"""Selected publication calculations from 016a_independent_supply_product_preprocessing.py."""
from __future__ import annotations
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path
RAW_ROOT = Path(os.environ.get("TPET_INPUT", Path(__file__).resolve().parents[2] / "inputs")).resolve()
CHIRPS_PATH = RAW_ROOT / "chirps-v3.0.monthly.nc"
ERA5_PATH = RAW_ROOT / "ERA5land_several_variables_1975_2025.nc"
SITH_PATH = RAW_ROOT / "SM.SiTHv2.A1982_2022.M.nc"

import netCDF4

import numpy as np

import pandas as pd

class Stage016aError(RuntimeError):
    """Raised when Stage 016a cannot proceed without unsafe assumptions."""

def periods_from_time(var: netCDF4.Variable) -> pd.PeriodIndex:
    dates = netCDF4.num2date(
        var[:],
        units=var.units,
        calendar=getattr(var, "calendar", "standard"),
        only_use_cftime_datetimes=False,
        only_use_python_datetimes=False,
    )
    return pd.PeriodIndex([f"{date.year:04d}-{date.month:02d}" for date in dates], freq="M")

def sanitize_raw(values: np.ndarray, fill_values: list[float]) -> np.ndarray:
    out = np.asarray(values, dtype=np.float32)
    for fill in fill_values:
        if np.isfinite(fill):
            out[np.isclose(out, fill, rtol=0.0, atol=max(1e-8, abs(fill) * 1e-7))] = np.nan
    out[np.abs(out) > 1e30] = np.nan
    return out

def coord_edges(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        raise Stage016aError("Coordinate requires at least two points.")
    edges = np.empty(len(values) + 1, dtype=float)
    edges[1:-1] = (values[:-1] + values[1:]) / 2.0
    edges[0] = values[0] - (values[1] - values[0]) / 2.0
    edges[-1] = values[-1] + (values[-1] - values[-2]) / 2.0
    return edges

def overlap_weights(source: np.ndarray, target: np.ndarray, latitude: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    src_edges = coord_edges(source)
    tgt_edges = coord_edges(target)
    result: list[tuple[np.ndarray, np.ndarray]] = []
    for lo_t, hi_t in zip(tgt_edges[:-1], tgt_edges[1:]):
        lo = np.maximum(src_edges[:-1], lo_t)
        hi = np.minimum(src_edges[1:], hi_t)
        overlap = np.maximum(hi - lo, 0.0)
        idx = np.where(overlap > 1e-12)[0]
        if latitude:
            weights = np.abs(np.sin(np.deg2rad(hi[idx])) - np.sin(np.deg2rad(lo[idx])))
        else:
            weights = np.deg2rad(overlap[idx])
        result.append((idx, weights.astype(float)))
    return result

def conservative_normed(
    values: np.ndarray,
    source_lat: np.ndarray,
    source_lon: np.ndarray,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
) -> np.ndarray:
    """Area-overlap conservative-normalized remapping for intensive monthly totals."""

    if source_lat[0] > source_lat[-1]:
        source_lat = source_lat[::-1]
        values = values[:, ::-1, :]
    if source_lon[0] > source_lon[-1]:
        source_lon = source_lon[::-1]
        values = values[:, :, ::-1]
    lat_weights = overlap_weights(source_lat, target_lat, latitude=True)
    lon_weights = overlap_weights(source_lon, target_lon, latitude=False)
    t = values.shape[0]
    lon_num = np.zeros((t, len(source_lat), len(target_lon)), dtype=np.float64)
    lon_den = np.zeros_like(lon_num)
    valid = np.isfinite(values)
    values0 = np.where(valid, values, 0.0).astype(np.float64)
    for j, (idx, weights) in enumerate(lon_weights):
        lon_num[:, :, j] = np.sum(values0[:, :, idx] * weights[None, None, :], axis=2)
        lon_den[:, :, j] = np.sum(valid[:, :, idx] * weights[None, None, :], axis=2)
    out = np.full((t, len(target_lat), len(target_lon)), np.nan, dtype=np.float32)
    for i, (idx, weights) in enumerate(lat_weights):
        numerator = np.sum(lon_num[:, idx, :] * weights[None, :, None], axis=1)
        denominator = np.sum(lon_den[:, idx, :] * weights[None, :, None], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, i, :] = np.where(denominator > 0, numerator / denominator, np.nan)
    return out

def bilinear_rectilinear(
    values: np.ndarray,
    source_lat: np.ndarray,
    source_lon: np.ndarray,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
) -> np.ndarray:
    if source_lat[0] > source_lat[-1]:
        source_lat = source_lat[::-1]
        values = values[:, ::-1, :]
    if source_lon[0] > source_lon[-1]:
        source_lon = source_lon[::-1]
        values = values[:, :, ::-1]
    yi1 = np.searchsorted(source_lat, target_lat, side="right")
    xi1 = np.searchsorted(source_lon, target_lon, side="right")
    yi1 = np.clip(yi1, 1, len(source_lat) - 1)
    xi1 = np.clip(xi1, 1, len(source_lon) - 1)
    yi0 = yi1 - 1
    xi0 = xi1 - 1
    wy = (target_lat - source_lat[yi0]) / (source_lat[yi1] - source_lat[yi0])
    wx = (target_lon - source_lon[xi0]) / (source_lon[xi1] - source_lon[xi0])
    corners = [
        (values[:, yi0[:, None], xi0[None, :]], (1 - wy)[:, None] * (1 - wx)[None, :]),
        (values[:, yi0[:, None], xi1[None, :]], (1 - wy)[:, None] * wx[None, :]),
        (values[:, yi1[:, None], xi0[None, :]], wy[:, None] * (1 - wx)[None, :]),
        (values[:, yi1[:, None], xi1[None, :]], wy[:, None] * wx[None, :]),
    ]
    numerator = np.zeros((values.shape[0], len(target_lat), len(target_lon)), dtype=np.float64)
    denominator = np.zeros_like(numerator)
    for corner, weight in corners:
        valid = np.isfinite(corner)
        numerator += np.where(valid, corner, 0.0) * weight[None, :, :]
        denominator += valid * weight[None, :, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(denominator > 0, numerator / denominator, np.nan)
    return out.astype(np.float32)

def load_chirps(
    target_lat: np.ndarray, target_lon: np.ndarray, tp: np.ndarray, logger: logging.Logger
) -> tuple[pd.PeriodIndex, np.ndarray]:
    with netCDF4.Dataset(CHIRPS_PATH) as ds:
        periods = periods_from_time(ds.variables["time"])
        lat = np.asarray(ds.variables["latitude"][:], dtype=float)
        lon = np.asarray(ds.variables["longitude"][:], dtype=float)
        lat_idx = np.where((lat >= target_lat.min() - 0.2) & (lat <= target_lat.max() + 0.2))[0]
        lon_idx = np.where((lon >= target_lon.min() - 0.2) & (lon <= target_lon.max() + 0.2))[0]
        lat_slice = slice(lat_idx.min(), lat_idx.max() + 1)
        lon_slice = slice(lon_idx.min(), lon_idx.max() + 1)
        sub_lat = lat[lat_slice]
        sub_lon = lon[lon_slice]
        var = ds.variables["precip"]
        var.set_auto_maskandscale(False)
        out = np.full((len(periods), len(target_lat), len(target_lon)), np.nan, dtype=np.float32)
        for start in range(0, len(periods), 12):
            end = min(start + 12, len(periods))
            logger.info("CHIRPS remap months %d-%d/%d", start + 1, end, len(periods))
            batch = sanitize_raw(var[start:end, lat_slice, lon_slice], [-9999.0])
            out[start:end] = conservative_normed(batch, sub_lat, sub_lon, target_lat, target_lon)
    out[:, ~tp] = np.nan
    return periods, out

def load_era5_sm(
    target_lat: np.ndarray, target_lon: np.ndarray, tp: np.ndarray, logger: logging.Logger
) -> tuple[pd.PeriodIndex, np.ndarray]:
    with netCDF4.Dataset(ERA5_PATH) as ds:
        periods = periods_from_time(ds.variables["valid_time"])
        lat = np.asarray(ds.variables["latitude"][:], dtype=float)
        lon = np.asarray(ds.variables["longitude"][:], dtype=float)
        lat_idx = np.where((lat >= target_lat.min() - 0.2) & (lat <= target_lat.max() + 0.2))[0]
        lon_idx = np.where((lon >= target_lon.min() - 0.2) & (lon <= target_lon.max() + 0.2))[0]
        lat_slice = slice(lat_idx.min(), lat_idx.max() + 1)
        lon_slice = slice(lon_idx.min(), lon_idx.max() + 1)
        sub_lat = lat[lat_slice]
        sub_lon = lon[lon_slice]
        var = ds.variables["swvl1"]
        var.set_auto_maskandscale(False)
        out = np.full((len(periods), len(target_lat), len(target_lon)), np.nan, dtype=np.float32)
        for start in range(0, len(periods), 24):
            end = min(start + 24, len(periods))
            logger.info("ERA5-Land SM bilinear months %d-%d/%d", start + 1, end, len(periods))
            batch = sanitize_raw(var[start:end, lat_slice, lon_slice], [])
            out[start:end] = bilinear_rectilinear(batch, sub_lat, sub_lon, target_lat, target_lon)
    out[:, ~tp] = np.nan
    return periods, out

def load_sith(
    target_lat: np.ndarray, target_lon: np.ndarray, tp: np.ndarray, logger: logging.Logger
) -> tuple[pd.PeriodIndex, np.ndarray]:
    with netCDF4.Dataset(SITH_PATH) as ds:
        periods = periods_from_time(ds.variables["time"])
        lat = np.asarray(ds.variables["lat"][:], dtype=float)
        lon = np.asarray(ds.variables["lon"][:], dtype=float)
        lat_idx = np.where((lat >= target_lat.min() - 0.2) & (lat <= target_lat.max() + 0.2))[0]
        lon_idx = np.where((lon >= target_lon.min() - 0.2) & (lon <= target_lon.max() + 0.2))[0]
        lat_slice = slice(lat_idx.min(), lat_idx.max() + 1)
        lon_slice = slice(lon_idx.min(), lon_idx.max() + 1)
        sub_lat = lat[lat_slice]
        sub_lon = lon[lon_slice]
        outputs = {
            "SM1": np.full((len(periods), len(target_lat), len(target_lon)), np.nan, dtype=np.float32),
        }
        for name in ["SM1"]:
            var = ds.variables[name]
            var.set_auto_maskandscale(False)
            for start in range(0, len(periods), 12):
                end = min(start + 12, len(periods))
                if start % 60 == 0:
                    logger.info("SiTHv2 %s bilinear months %d-%d/%d", name, start + 1, end, len(periods))
                raw = np.asarray(var[start:end, lon_slice, lat_slice], dtype=np.float32).transpose(0, 2, 1)
                raw[raw == -999] = np.nan
                decoded = raw / np.float32(10000.0)
                outputs[name][start:end] = bilinear_rectilinear(decoded, sub_lat, sub_lon, target_lat, target_lon)
    for arr in outputs.values():
        arr[:, ~tp] = np.nan
    return periods, outputs["SM1"]

