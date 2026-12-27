"""Selected publication calculations from 003_prepare_reference_grid_and_mask.py."""
from __future__ import annotations
import pandas as pd
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path
RAW_ROOT = Path(os.environ.get("TPET_INPUT", Path(__file__).resolve().parents[2] / "inputs")).resolve()
SHAPEFILE = RAW_ROOT / "qingzang.shp"

import geopandas as gpd

import numpy as np

from shapely.geometry import Point

LAT_MIN = 25.0

LAT_MAX = 45.0

LON_MIN = 70.0

LON_MAX = 110.0

RESOLUTION = 0.25

EARTH_RADIUS_M = 6_371_008.8

def build_edges(min_value: float, max_value: float, resolution: float) -> np.ndarray:
    count = int(round((max_value - min_value) / resolution))
    return min_value + np.arange(count + 1, dtype=float) * resolution

def build_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lon_edges = build_edges(LON_MIN, LON_MAX, RESOLUTION)
    lat_edges = build_edges(LAT_MIN, LAT_MAX, RESOLUTION)
    lon = (lon_edges[:-1] + lon_edges[1:]) / 2.0
    lat = (lat_edges[:-1] + lat_edges[1:]) / 2.0
    return lon, lat, lon_edges, lat_edges

def load_tp_geometry(logger: logging.Logger):
    if not SHAPEFILE.exists():
        raise FileNotFoundError(f"Missing shapefile: {SHAPEFILE}")
    gdf = gpd.read_file(SHAPEFILE)
    source_crs = gdf.crs
    logger.info("Read shapefile: %s", SHAPEFILE)
    logger.info("Shapefile CRS: %s", source_crs)

    crs_converted = False
    if source_crs is None:
        logger.warning("Shapefile CRS missing; assuming EPSG:4326 for grid intersection")
    elif str(source_crs).upper() not in {"EPSG:4326", "WGS84"}:
        gdf = gdf.to_crs("EPSG:4326")
        crs_converted = True
        logger.info("Converted shapefile CRS to EPSG:4326")

    gdf = gdf[gdf.geometry.notna()].copy()
    if len(gdf) == 0:
        raise RuntimeError("No valid geometries found in shapefile")
    try:
        geometry = gdf.geometry.union_all()
    except AttributeError:
        geometry = gdf.unary_union
    if not geometry.is_valid:
        geometry = geometry.buffer(0)
        logger.info("Applied buffer(0) to repair TP geometry")
    return geometry, str(source_crs), crs_converted, len(gdf)

def make_center_mask(geometry, lon: np.ndarray, lat: np.ndarray, logger: logging.Logger) -> np.ndarray:
    mask = np.zeros((len(lat), len(lon)), dtype=np.uint8)
    for j, y in enumerate(lat):
        for i, x in enumerate(lon):
            point = Point(float(x), float(y))
            if geometry.covers(point):
                mask[j, i] = 1
        if (j + 1) % 20 == 0:
            logger.info("Masked %d/%d latitude rows", j + 1, len(lat))
    return mask

def cell_area_weights(lon_edges: np.ndarray, lat_edges: np.ndarray) -> np.ndarray:
    dlon = np.deg2rad(np.diff(lon_edges))
    lat_south = np.deg2rad(lat_edges[:-1])
    lat_north = np.deg2rad(lat_edges[1:])
    strip_area = (EARTH_RADIUS_M**2) * (np.sin(lat_north) - np.sin(lat_south))
    return np.outer(strip_area, dlon)

