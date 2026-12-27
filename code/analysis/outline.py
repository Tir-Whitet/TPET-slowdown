"""Selected publication calculations from build_b01_source_data.py."""
from __future__ import annotations
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path
RAW_ROOT = Path(os.environ.get("TPET_INPUT", Path(__file__).resolve().parents[2] / "inputs")).resolve()
TP_SHP=RAW_ROOT/"qingzang.shp"

import numpy as np

import pandas as pd

import shapefile

def boundary_rows() -> pd.DataFrame:
    rows = []
    segment_id = 0
    for shape_index, shape in enumerate(shapefile.Reader(str(TP_SHP)).shapes()):
        points = np.asarray(shape.points, float)
        parts = list(shape.parts) + [len(points)]
        for start, stop in zip(parts[:-1], parts[1:]):
            for order, (lon, lat) in enumerate(points[start:stop]):
                rows.append(
                    {
                        "record_type": "tp_boundary",
                        "segment_id": segment_id,
                        "vertex_order": order,
                        "shape_index": shape_index,
                        "lon": lon,
                        "lat": lat,
                        "input_origin": str(TP_SHP),
                    }
                )
            segment_id += 1
    return pd.DataFrame(rows)

