"""Selected source preparation. Supply authorized inputs. Return an in-memory Dataset."""
import os
import re
import glob
import numpy as np
import pandas as pd
import xarray as xr
from pyhdf.SD import SD, SDC


# =========================
# Basic settings
# =========================

REGION = {
    "lat_min": 25.0,
    "lat_max": 45.0,
    "lon_min": 70.0,
    "lon_max": 110.0,
}

GLASS_RES = 0.05
LV = 2.45e6  # J kg-1


# =========================
# Utilities
# =========================

def parse_glass_date_from_filename(path: str) -> pd.Timestamp:
    """
    Parse GLASS filename date, e.g.
    GLASS11B02.V50.A1981241.2023090.hdf -> 1981 DOY 241
    """
    name = os.path.basename(path)
    m = re.search(r"\.A(\d{4})(\d{3})\.", name)
    if m is None:
        raise ValueError(f"Cannot parse date from filename: {name}")

    year = int(m.group(1))
    doy = int(m.group(2))
    return pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=doy - 1)


def glass_global_lat_lon(res: float = 0.05):
    """
    GLASS 0.05-degree global GEO grid.
    PixelRegistration = HDFE_CENTER.
    Shape: lat 3600, lon 7200.
    """
    lon = np.linspace(-180 + res / 2, 180 - res / 2, int(360 / res))
    lat = np.linspace(90 - res / 2, -90 + res / 2, int(180 / res))
    return lat, lon


def get_region_indices(region=REGION, res: float = 0.05):
    lat, lon = glass_global_lat_lon(res)

    lat_idx = np.where(
        (lat >= region["lat_min"]) & (lat <= region["lat_max"])
    )[0]

    lon_idx = np.where(
        (lon >= region["lon_min"]) & (lon <= region["lon_max"])
    )[0]

    lat_sub = lat[lat_idx]
    lon_sub = lon[lon_idx]

    # 原始 GLASS 纬度是从北到南，这里统一改成升序
    if lat_sub[0] > lat_sub[-1]:
        lat_sub = lat_sub[::-1]
        reverse_lat = True
    else:
        reverse_lat = False

    return lat_idx, lon_idx, lat_sub, lon_sub, reverse_lat


def read_glass_hdf_region(hdf_path: str, region=REGION) -> np.ndarray:
    """
    Read one GLASS HDF file, apply scale factor, mask invalid values,
    and crop to the target region.

    Output shape: lat, lon
    Output unit: W m-2
    """
    lat_idx, lon_idx, lat_sub, lon_sub, reverse_lat = get_region_indices(region)

    hdf = SD(hdf_path, SDC.READ)
    sds = hdf.select("ET")
    attrs = sds.attributes()

    raw = sds[:].astype("float32")

    fill_value = attrs.get("_FillValue", None)
    valid_range = attrs.get("valid_range", None)
    scale_factor = attrs.get("scale_factor", 1.0)
    add_offset = attrs.get("add_offset", 0.0)

    # 先裁剪，减少内存占用
    data = raw[np.ix_(lat_idx, lon_idx)]

    if reverse_lat:
        data = data[::-1, :]

    mask = np.zeros(data.shape, dtype=bool)

    if fill_value is not None:
        mask |= data == fill_value

    if valid_range is not None:
        mask |= (data < valid_range[0]) | (data > valid_range[1])

    data = data * scale_factor + add_offset
    data = data.astype("float32")
    data[mask] = np.nan

    hdf.end()

    return data


# =========================
# Step 1: Merge 8-day HDF files
# =========================

def merge_glass_hdf_to_nc(
    input_root: str,
    sensor_name: str = "AVHRR",
):
    """
    Merge all GLASS HDF files under input_root into one regional 8-day nc file.

    Output:
        ET(time, lat, lon)
    Unit:
        W m-2
    """
    files = glob.glob(os.path.join(input_root, "**", "*.hdf"), recursive=True)
    files = sorted(files, key=parse_glass_date_from_filename)

    if len(files) == 0:
        raise FileNotFoundError(f"No HDF files found under: {input_root}")

    print(f"[{sensor_name}] Found {len(files)} HDF files.")

    lat_idx, lon_idx, lat_sub, lon_sub, reverse_lat = get_region_indices(REGION)

    times = [parse_glass_date_from_filename(f) for f in files]
    # Prevent silent use of the incomplete restored AVHRR directory.
    if len(times) != 1902 or len(set(times)) != 1902 or not {
        pd.Timestamp("1993-06-18"), pd.Timestamp("1997-12-27")
    }.issubset(times):
        raise ValueError("This input list differs from the 1,902-date AVHRR archive. See DATA_SOURCES.md.")

    arrays = []
    for i, f in enumerate(files, 1):
        if i % 100 == 0 or i == 1 or i == len(files):
            print(f"[{sensor_name}] Reading {i}/{len(files)}: {os.path.basename(f)}")
        arrays.append(read_glass_hdf_region(f, REGION))

    data = np.stack(arrays, axis=0).astype("float32")

    ds = xr.Dataset(
        data_vars={
            "ET": (("time", "lat", "lon"), data)
        },
        coords={
            "time": pd.DatetimeIndex(times),
            "lat": lat_sub.astype("float64"),
            "lon": lon_sub.astype("float64"),
        },
        attrs={
            "title": f"Regional GLASS {sensor_name} ET 8-day data over Tibetan Plateau domain",
            "source": "GLASS ET 8-Day 0.05-degree GEO Grid",
            "sensor": sensor_name,
            "spatial_resolution": "0.05 degree",
            "temporal_resolution": "8-day",
            "region": "25-45N, 70-110E",
            "processing": (
                "Read from GLASS HDF using pyhdf; applied scale_factor and add_offset; "
                "masked _FillValue and values outside valid_range; cropped to regional domain."
            ),
            "created_by": "merge_glass_hdf_to_nc",
        },
    )

    ds["ET"].attrs.update({
        "long_name": "GLASS 8-day evapotranspiration latent heat flux",
        "units": "W m-2",
        "original_sds_name": "ET",
        "note": "This is the scaled 8-day GLASS ET field before conversion to monthly accumulated water depth.",
    })

    ds["lat"].attrs.update({
        "standard_name": "latitude",
        "units": "degrees_north",
    })

    ds["lon"].attrs.update({
        "standard_name": "longitude",
        "units": "degrees_east",
    })


    return ds
