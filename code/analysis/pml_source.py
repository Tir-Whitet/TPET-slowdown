"""Selected source preparation. Supply authorized inputs. Return an in-memory Dataset."""
import os
import glob

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import xarray as xr
VAR_NAME = "E"

LAT_MIN, LAT_MAX = 25.0, 45.0
LON_MIN, LON_MAX = 70.0, 110.0
RES = 0.1

# 标准 0.1°中心点坐标
LAT_STD = np.round(np.arange(LAT_MIN + RES / 2, LAT_MAX, RES), 2)  # 25.05 ... 44.95
LON_STD = np.round(np.arange(LON_MIN + RES / 2, LON_MAX, RES), 2)  # 70.05 ... 109.95



def _subset_latlon_robust(da, lat_name="latitude", lon_name="longitude"):
    """
    兼容升序/降序纬度、经度。
    """
    lat = da[lat_name].values
    lon = da[lon_name].values

    if lat[0] < lat[-1]:
        da = da.sel({lat_name: slice(LAT_MIN, LAT_MAX)})
    else:
        da = da.sel({lat_name: slice(LAT_MAX, LAT_MIN)})

    if lon[0] < lon[-1]:
        da = da.sel({lon_name: slice(LON_MIN, LON_MAX)})
    else:
        da = da.sel({lon_name: slice(LON_MAX, LON_MIN)})

    return da


def preprocess_one_pml_file(path):
    """
    读取并处理单个年度 PML 文件。
    最关键步骤：裁剪后强制赋予统一标准坐标，避免 open_mfdataset 按近似坐标取并集。
    """
    ds = xr.open_dataset(path, decode_times=True)
    da = ds[VAR_NAME]

    da = _subset_latlon_robust(da, lat_name="latitude", lon_name="longitude")

    # 统一命名
    da = da.rename({"latitude": "lat", "longitude": "lon"})
    da = da.transpose("time", "lat", "lon")

    # 排序到 lat/lon 升序
    da = da.sortby("lat")
    da = da.sortby("lon")

    # 检查裁剪后的尺寸
    nlat = da.sizes["lat"]
    nlon = da.sizes["lon"]

    if nlat != len(LAT_STD) or nlon != len(LON_STD):
        raise ValueError(
            f"Unexpected cropped shape in {path}\n"
            f"Got nlat={nlat}, nlon={nlon}; "
            f"expected nlat={len(LAT_STD)}, nlon={len(LON_STD)}.\n"
            f"lat range: {float(da.lat.min())} to {float(da.lat.max())}; "
            f"lon range: {float(da.lon.min())} to {float(da.lon.max())}"
        )

    # 强制覆盖坐标
    da = da.assign_coords(
        lat=("lat", LAT_STD),
        lon=("lon", LON_STD),
    )

    # FillValue处理：xarray一般会自动解码成NaN；这里再保险
    da = da.where(da > -1e30)

    da = da.rename("ET")
    da.attrs.clear()
    da.attrs.update({
        "long_name": "Total evaporation from PML-V2.2c",
        "units": "mm/month",
        "source_variable": "E",
        "source_long_name": "Total Evaporation (E = ET + Ew)",
        "note": (
            "Renamed to ET for file consistency. "
            "Physically it represents PML total evaporation E = ET + Ew."
        ),
    })

    ds.close()
    return da.to_dataset(name="ET")


def merge_pml22_clean(IN_DIR):
    files = sorted(glob.glob(os.path.join(IN_DIR, "PML-V2.2c_E_*.nc")))

    if len(files) == 0:
        raise FileNotFoundError(f"No PML files found in: {IN_DIR}")

    print(f"Found {len(files)} PML yearly files.")
    print("First file:", files[0])
    print("Last  file:", files[-1])

    ds_list = []

    for f in files:
        print("Processing:", os.path.basename(f))
        ds_y = preprocess_one_pml_file(f)

        # 每年内部检查
        if ds_y.sizes["lat"] != len(LAT_STD) or ds_y.sizes["lon"] != len(LON_STD):
            raise RuntimeError(f"Bad shape after preprocess: {f}")

        ds_list.append(ds_y)

    # 不用 combine_by_coords，直接按 time 拼接
    ds = xr.concat(
        ds_list,
        dim="time",
        data_vars="minimal",
        coords="minimal",
        compat="override",
        join="override",
    )

    ds = ds.sortby("time")

    # 去重时间，防止重复月份
    time_index = pd.Index(pd.to_datetime(ds.time.values))
    if time_index.has_duplicates:
        print("Warning: duplicated time detected, keeping first occurrence.")
        _, unique_idx = np.unique(ds.time.values, return_index=True)
        ds = ds.isel(time=np.sort(unique_idx))

    # 最终检查坐标
    lat = ds["lat"].values
    lon = ds["lon"].values

    assert ds.sizes["lat"] == 200, ds.sizes["lat"]
    assert ds.sizes["lon"] == 400, ds.sizes["lon"]
    assert not pd.Index(lat).has_duplicates
    assert not pd.Index(lon).has_duplicates
    assert np.allclose(lat, LAT_STD)
    assert np.allclose(lon, LON_STD)

    valid_frac = float(np.isfinite(ds["ET"].isel(time=0)).sum().values) / ds["ET"].isel(time=0).size
    print("Final dataset:")
    print(ds)

    return ds
