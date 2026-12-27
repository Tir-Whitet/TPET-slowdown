"""Selected publication calculations from 004_preprocess_et_products_to_monthly.py."""
from __future__ import annotations
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

import numpy as np

import pandas as pd

import xarray as xr

class ProcessingError(RuntimeError):
    """Raised when a product cannot be safely processed."""

def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()

def conversion_branch(rule: dict[str, Any]) -> str:


    temporal = normalize_text(rule.get("temporal_meaning")).lower()
    unit = normalize_text(rule.get("source_unit")).lower()
    raw_scale = rule.get("raw_scale_factor")

    if temporal == "monthly_total" and raw_scale not in {None, "", "null"}:
        return "monthly_total_raw_scale_factor"
    if temporal == "monthly_total" and unit in {"mm/month", "mm month-1", "mm mon-1", "mm.month-1"}:
        return "monthly_total_direct"
    if temporal == "monthly_mean_daily_rate":
        return "monthly_mean_daily_rate"
    if temporal == "monthly_mean_daily_accumulation":
        return "monthly_mean_daily_accumulation"
    return "unsupported"

def timestamps_from_values(values: Any) -> list[pd.Timestamp]:
    timestamps: list[pd.Timestamp] = []
    for value in np.ravel(np.asarray(values, dtype=object)):
        try:
            timestamp = pd.Timestamp(value)
        except Exception:
            try:
                timestamp = pd.Timestamp(str(value))
            except Exception:
                continue
        if not pd.isna(timestamp):
            timestamps.append(timestamp.tz_localize(None) if timestamp.tzinfo else timestamp)
    return timestamps

def mask_fill_values_from_attrs(da: xr.DataArray) -> xr.DataArray:
    masked = da.astype("float32")
    for key in ["_FillValue", "missing_value", "nodatavals"]:
        value = da.attrs.get(key)
        if isinstance(value, (list, tuple, np.ndarray)):
            values = np.ravel(value)
        else:
            values = [value]
        for item in values:
            numeric = numeric_rule_value(item)
            if numeric is not None:
                masked = masked.where(masked != np.float32(numeric))
    return masked

def decoded_time_starts(ds: xr.Dataset, time_name: str = "time") -> list[pd.Timestamp]:
    if time_name not in ds:
        return []
    return timestamps_from_values(ds[time_name].values)

def find_coord_name(ds: xr.Dataset | xr.DataArray, candidates: list[str]) -> str:
    names = set(ds.coords) | set(ds.dims)
    for candidate in candidates:
        if candidate in names:
            return candidate
    lower_map = {name.lower(): name for name in names}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    raise ProcessingError(f"Could not identify coordinate from candidates: {candidates}")

def days_in_each_time_step(da: xr.DataArray) -> xr.DataArray:
    time_name = find_coord_name(da, ["time", "valid_time"])
    days = da[time_name].dt.days_in_month.astype("float32")
    return days

def numeric_rule_value(value: Any, default: float | None = None) -> float | None:
    if value in {None, "", "null"}:
        return default
    try:
        return float(value)
    except Exception:
        return default

def mask_invalid_raw_values(da: xr.DataArray, rule: dict[str, Any]) -> xr.DataArray:
    masked = da.astype("float32")
    for key in ["raw_fill_value", "fill_value", "missing_value"]:
        value = rule.get(key)
        numeric = numeric_rule_value(value)
        if numeric is not None:
            masked = masked.where(masked != np.float32(numeric))
    return masked

def convert_to_mm_month(rule: dict[str, Any], da: xr.DataArray) -> tuple[xr.DataArray, str]:
    branch = conversion_branch(rule)
    method = normalize_text(rule.get("unit_conversion_method"))

    if branch == "monthly_total_direct":
        return da.astype("float32"), method or "direct mm/month to mm month-1"

    if branch == "monthly_total_raw_scale_factor":
        scale = numeric_rule_value(rule.get("raw_scale_factor"), default=1.0)
        converted = mask_invalid_raw_values(da, rule) * np.float32(scale)
        return converted, method or f"monthly total raw values multiplied by raw_scale_factor={scale}"

    if branch == "monthly_mean_daily_rate":
        scale = numeric_rule_value(rule.get("raw_scale_factor"), default=1.0)
        converted = mask_invalid_raw_values(da, rule) * np.float32(scale) * days_in_each_time_step(da)
        return converted, method or f"raw monthly mean daily rate multiplied by {scale} and days in month"

    if branch == "monthly_mean_daily_accumulation":
        converted = da.astype("float32") * np.float32(-1000.0) * days_in_each_time_step(da)
        return converted, method or "ERA5-Land evaporation sign-reversed and converted from m/day to mm/month"

    raise ProcessingError(f"Unsupported or unapproved conversion branch: {branch}")

def source_periods_from_time_coord(
    starts: list[pd.Timestamp], default_days: int = 8
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    periods: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for index, start in enumerate(starts):
        default_end = start + pd.Timedelta(days=default_days)
        if index + 1 < len(starts):
            next_start = starts[index + 1]
            delta_days = (next_start - start).days
            if 0 < delta_days <= default_days:
                end = next_start
            else:
                end = default_end
        else:
            end = default_end
        periods.append((start, end))
    return periods

def calendar_month_starts_for_periods(
    periods: list[tuple[pd.Timestamp, pd.Timestamp]]
) -> pd.DatetimeIndex:
    if not periods:
        return pd.DatetimeIndex([], name="time")
    start = pd.Timestamp(year=periods[0][0].year, month=periods[0][0].month, day=1)
    final_day = periods[-1][1] - pd.Timedelta(days=1)
    end = pd.Timestamp(year=final_day.year, month=final_day.month, day=1)
    return pd.date_range(start, end, freq="MS", name="time")

def overlap_days_for_month(
    period_start: pd.Timestamp,
    period_end_exclusive: pd.Timestamp,
    month_start: pd.Timestamp,
) -> int:
    month_end_exclusive = month_start + pd.offsets.MonthBegin(1)
    overlap_start = max(period_start, month_start)
    overlap_end = min(period_end_exclusive, pd.Timestamp(month_end_exclusive))
    days = (overlap_end - overlap_start).days
    return max(0, int(days))

def standardize_lat_lon_dims(da: xr.DataArray) -> xr.DataArray:
    lat_name = find_coord_name(da, ["lat", "latitude", "Y", "y"])
    lon_name = find_coord_name(da, ["lon", "longitude", "X", "x"])

    if lat_name != "lat":
        da = da.rename({lat_name: "lat"})
        lat_name = "lat"
    if lon_name != "lon":
        if lon_name in da.dims:
            da = da.rename({lon_name: "lon"})
        else:
            lon_dim = str(da[lon_name].dims[0])
            da = da.swap_dims({lon_dim: lon_name}).rename({lon_name: "lon"})
    if "lat" in da.coords and "lat" not in da.dims:
        lat_dim = str(da["lat"].dims[0])
        da = da.swap_dims({lat_dim: "lat"})
    if "lon" in da.coords and "lon" not in da.dims:
        lon_dim = str(da["lon"].dims[0])
        da = da.swap_dims({lon_dim: "lon"})
    return da

def glass_monthly(path, source_variable, logger, lv=2.45e6):
    """Merged, already scaled AVHRR LE in W m-2."""
    rule = {"product_version":"AVHRR_ET_merged"}
    with xr.open_dataset(path, decode_times=True, mask_and_scale=False) as ds:
        if source_variable not in ds.data_vars:
            raise ProcessingError(f"GLASS source variable missing in {path}: {source_variable}")
        da = ds[source_variable]
        da = standardize_lat_lon_dims(da)
        da = mask_fill_values_from_attrs(da)
        starts = decoded_time_starts(ds, "time")
        if not starts:
            raise ProcessingError(f"GLASS time coordinate could not be decoded: {path}")
        periods = source_periods_from_time_coord(starts, default_days=8)
        month_starts = calendar_month_starts_for_periods(periods)
        monthly_arrays: list[xr.DataArray] = []
        processing_text = normalize_text(ds.attrs.get("processing")).lower()
        scale_note = (
            "merged input already scaled; no raw 0.01 factor applied"
            if "applied scale_factor" in processing_text or str(da.dtype).startswith("float")
            else "scale status requires manual review; no raw 0.01 factor applied in this run"
        )
        logger.info(
            "GLASS %s processing %d periods into %d monthly outputs; %s",
            rule.get("product_version"),
            len(periods),
            len(month_starts),
            scale_note,
        )
        for month_index, month_start in enumerate(month_starts, start=1):
            if month_index == 1 or month_index % 60 == 0 or month_index == len(month_starts):
                logger.info(
                    "GLASS %s aggregating month %d/%d: %s",
                    rule.get("product_version"),
                    month_index,
                    len(month_starts),
                    month_start.strftime("%Y-%m"),
                )
            contribution: xr.DataArray | None = None
            for period_index, (period_start, period_end) in enumerate(periods):
                overlap_days = overlap_days_for_month(period_start, period_end, month_start)
                if overlap_days <= 0:
                    continue
                term = da.isel(time=period_index) * np.float32(overlap_days * 86400.0 / lv)
                contribution = term if contribution is None else contribution + term
            if contribution is None:
                template = da.isel(time=0).astype("float32") * np.float32(np.nan)
                contribution = template
            contribution = contribution.expand_dims(time=[np.datetime64(month_start)])
            monthly_arrays.append(contribution.load())
    return xr.concat(monthly_arrays, dim="time")

# Selected entries from the preprocessing inventory. BESS requires unscaled integers.
MONTHLY_RULES = {
    "PML2.2": dict(temporal_meaning="monthly_total", source_unit="mm month-1"),
    "GLEAM4.2a": dict(temporal_meaning="monthly_total", source_unit="mm.month-1"),
    "BESSv2": dict(temporal_meaning="monthly_mean_daily_rate",raw_scale_factor=0.01,raw_fill_value=-9999),
    "ERA5-Land": dict(temporal_meaning="monthly_mean_daily_accumulation"),
}
