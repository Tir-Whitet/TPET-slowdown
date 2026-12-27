"""Selected publication calculations from 008_remap_to_025deg.py."""
from __future__ import annotations
import xarray as xr
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

from dataclasses import dataclass

import numpy as np

TARGET_RESOLUTION = 0.25

LAT_MIN = 25.0

LAT_MAX = 45.0

LON_MIN = 70.0

LON_MAX = 110.0

class RemapError(RuntimeError):
    """Raised when remapping cannot proceed safely."""

@dataclass(frozen=True)
class TargetGrid:
    lat: np.ndarray
    lon: np.ndarray
    mask: np.ndarray

def apply_target_mask(values: np.ndarray, target: TargetGrid) -> np.ndarray:
    out = values.astype("float32", copy=False)
    mask = target.mask.astype(bool)
    out[:, ~mask] = np.nan
    return out

def target_indices_for_source(values: np.ndarray, min_edge: float, max_edge: float, n_target: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.floor((values.astype(float) - min_edge) / TARGET_RESOLUTION).astype("int32")
    inside = (values >= min_edge) & (values < max_edge) & (idx >= 0) & (idx < n_target)
    positions = np.where(inside)[0].astype("int32")
    return positions, idx[positions]

def choose_time_chunk(selected_cell_count: int, time_count: int) -> int:
    if selected_cell_count >= 5_000_000:
        return 1
    if selected_cell_count >= 1_000_000:
        return 3
    if selected_cell_count >= 250_000:
        return 6
    if time_count >= 480:
        return 24
    return 36

def aggregate_to_target(da: xr.DataArray, target: TargetGrid, logger: logging.Logger, product_id: str) -> np.ndarray:
    src_lat = np.asarray(da["lat"].values, dtype=float)
    src_lon = np.asarray(da["lon"].values, dtype=float)
    row_positions, target_lat_idx = target_indices_for_source(src_lat, LAT_MIN, LAT_MAX, len(target.lat))
    col_positions, target_lon_idx = target_indices_for_source(src_lon, LON_MIN, LON_MAX, len(target.lon))
    if row_positions.size == 0 or col_positions.size == 0:
        raise RemapError(f"{product_id} has no source cells inside target bbox.")

    target_flat = (
        target_lat_idx[:, None].astype("int32") * np.int32(len(target.lon))
        + target_lon_idx[None, :].astype("int32")
    ).ravel()
    lat_weights = np.cos(np.deg2rad(src_lat[row_positions])).astype("float32")
    weights_flat = np.repeat(lat_weights, len(col_positions)).astype("float32")
    selected_cell_count = int(len(target_flat))
    out_shape = (da.sizes["time"], len(target.lat), len(target.lon))
    out = np.full(out_shape, np.nan, dtype="float32")
    chunk = choose_time_chunk(selected_cell_count, da.sizes["time"])
    target_size = len(target.lat) * len(target.lon)

    logger.info(
        "%s aggregation mapping: source rows=%d cols=%d selected_cells=%d time_chunk=%d",
        product_id,
        len(row_positions),
        len(col_positions),
        selected_cell_count,
        chunk,
    )

    for start in range(0, da.sizes["time"], chunk):
        stop = min(start + chunk, da.sizes["time"])
        block = da.isel(time=slice(start, stop), lat=row_positions, lon=col_positions).values
        block = np.asarray(block, dtype="float32")
        flat = block.reshape(block.shape[0], -1)
        for local_t in range(flat.shape[0]):
            values = flat[local_t]
            valid = np.isfinite(values)
            if not bool(valid.any()):
                continue
            numerator = np.bincount(
                target_flat[valid],
                weights=(values[valid] * weights_flat[valid]).astype("float64"),
                minlength=target_size,
            )
            denominator = np.bincount(
                target_flat[valid],
                weights=weights_flat[valid].astype("float64"),
                minlength=target_size,
            )
            remapped = np.divide(
                numerator,
                denominator,
                out=np.full(target_size, np.nan, dtype="float64"),
                where=denominator > 0,
            )
            out[start + local_t, :, :] = remapped.reshape(len(target.lat), len(target.lon)).astype("float32")
        if stop == da.sizes["time"] or stop % max(chunk * 12, 12) == 0:
            logger.info("%s aggregated time slices %d/%d", product_id, stop, da.sizes["time"])

    return apply_target_mask(out, target)

