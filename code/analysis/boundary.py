"""Selected publication calculations from 0330_central_boundary_closure_and_decomposition.py."""
from __future__ import annotations
import xarray as xr
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

import math

from collections import defaultdict, deque

from dataclasses import asdict, dataclass

import numpy as np

import pandas as pd

from scipy import ndimage, stats

YEARS = np.arange(1982, 2023)

WARM_MONTHS = (5, 6, 7, 8, 9)

EARTH_RADIUS_M = 6_371_008.8

@dataclass
class Face:
    face_id: int
    inside_i: int
    inside_j: int
    outside_i: int
    outside_j: int
    side: str
    normal_x: int
    normal_y: int
    node1_i: int
    node1_j: int
    node2_i: int
    node2_j: int
    midpoint_lon: float
    midpoint_lat: float
    length_m: float
    cutoff_reason: str
    macro_boundary: str = "Unassigned"

    @property
    def node1(self) -> tuple[int, int]:
        return (self.node1_i, self.node1_j)

    @property
    def node2(self) -> tuple[int, int]:
        return (self.node2_i, self.node2_j)

def edges_from_centers(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, float)
    mid = (values[:-1] + values[1:]) / 2.0
    first = values[0] - (values[1] - values[0]) / 2.0
    last = values[-1] + (values[-1] - values[-2]) / 2.0
    return np.concatenate(([first], mid, [last]))

def edge_components(faces: list[Face], face_ids: list[int]) -> list[list[int]]:
    node_to_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    selected = set(face_ids)
    face_by_id = {face.face_id: face for face in faces}
    for face_id in face_ids:
        face = face_by_id[face_id]
        node_to_faces[face.node1].append(face_id)
        node_to_faces[face.node2].append(face_id)
    components: list[list[int]] = []
    unseen = set(selected)
    while unseen:
        start = unseen.pop()
        component = [start]
        queue = deque([start])
        while queue:
            current = queue.popleft()
            face = face_by_id[current]
            for node in (face.node1, face.node2):
                for neighbour in node_to_faces[node]:
                    if neighbour in unseen:
                        unseen.remove(neighbour)
                        component.append(neighbour)
                        queue.append(neighbour)
        components.append(sorted(component))
    return sorted(components, key=lambda group: min(group))

def mask_topology(mask: np.ndarray) -> tuple[int, list[np.ndarray]]:
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
    _, n_components = ndimage.label(mask, structure=structure)
    padded_outside = np.pad(~mask, 1, constant_values=True)
    labels, n_outside = ndimage.label(padded_outside, structure=structure)
    border_labels = set(np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))))
    hole_cells = [
        np.argwhere(labels[1:-1, 1:-1] == label)
        for label in range(1, n_outside + 1)
        if label not in border_labels
    ]
    return int(n_components), hole_cells

def build_faces(
    central: np.ndarray,
    tp: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> tuple[list[Face], dict[str, Any]]:
    lat_edges = edges_from_centers(lat)
    lon_edges = edges_from_centers(lon)
    nlat, nlon = central.shape
    faces: list[Face] = []
    side_specs = {
        "W": (0, -1, -1, 0),
        "E": (0, 1, 1, 0),
        "S": (-1, 0, 0, -1),
        "N": (1, 0, 0, 1),
    }
    for i, j in np.argwhere(central):
        for side, (di, dj, nx, ny) in side_specs.items():
            oi, oj = int(i + di), int(j + dj)
            outside_grid = oi < 0 or oi >= nlat or oj < 0 or oj >= nlon
            if not outside_grid and central[oi, oj]:
                continue
            if side == "W":
                node1, node2 = (int(i), int(j)), (int(i + 1), int(j))
                midpoint_lon = float(lon_edges[j])
                midpoint_lat = float(lat[i])
                length = EARTH_RADIUS_M * math.radians(float(lat_edges[i + 1] - lat_edges[i]))
            elif side == "E":
                node1, node2 = (int(i), int(j + 1)), (int(i + 1), int(j + 1))
                midpoint_lon = float(lon_edges[j + 1])
                midpoint_lat = float(lat[i])
                length = EARTH_RADIUS_M * math.radians(float(lat_edges[i + 1] - lat_edges[i]))
            elif side == "S":
                node1, node2 = (int(i), int(j)), (int(i), int(j + 1))
                midpoint_lon = float(lon[j])
                midpoint_lat = float(lat_edges[i])
                length = (
                    EARTH_RADIUS_M
                    * math.cos(math.radians(midpoint_lat))
                    * math.radians(float(lon_edges[j + 1] - lon_edges[j]))
                )
            else:
                node1, node2 = (int(i + 1), int(j)), (int(i + 1), int(j + 1))
                midpoint_lon = float(lon[j])
                midpoint_lat = float(lat_edges[i + 1])
                length = (
                    EARTH_RADIUS_M
                    * math.cos(math.radians(midpoint_lat))
                    * math.radians(float(lon_edges[j + 1] - lon_edges[j]))
                )

            cutoff = "none"
            if not outside_grid and tp[oi, oj]:
                # Robustly identify faces excluded by the locked longitude
                # criterion.  No floating-point face-longitude equality is used.
                if side == "W" and lon[oj] < 82.0 <= lon[j]:
                    cutoff = "west_longitude_criterion"
                elif side == "E" and lon[j] < 90.0 <= lon[oj]:
                    cutoff = "east_longitude_criterion"

            faces.append(
                Face(
                    face_id=len(faces),
                    inside_i=int(i),
                    inside_j=int(j),
                    outside_i=oi,
                    outside_j=oj,
                    side=side,
                    normal_x=nx,
                    normal_y=ny,
                    node1_i=node1[0],
                    node1_j=node1[1],
                    node2_i=node2[0],
                    node2_j=node2[1],
                    midpoint_lon=midpoint_lon,
                    midpoint_lat=midpoint_lat,
                    length_m=float(length),
                    cutoff_reason=cutoff,
                )
            )

    west = [face.face_id for face in faces if face.cutoff_reason == "west_longitude_criterion"]
    east = [face.face_id for face in faces if face.cutoff_reason == "east_longitude_criterion"]
    residual = [face.face_id for face in faces if face.face_id not in set(west + east)]
    full_components = edge_components(faces, [face.face_id for face in faces])
    west_components = edge_components(faces, west) if west else []
    east_components = edge_components(faces, east) if east else []
    residual_components = edge_components(faces, residual) if residual else []

    node_degrees: dict[tuple[int, int], int] = defaultdict(int)
    for face in faces:
        node_degrees[face.node1] += 1
        node_degrees[face.node2] += 1

    mask_components, hole_cells = mask_topology(central)
    holes = len(hole_cells)
    strict_simple = bool(
        mask_components == 1
        and holes == 0
        and len(full_components) == 1
        and all(value == 2 for value in node_degrees.values())
        and len(west_components) == 1
        and len(east_components) == 1
        and len(residual_components) == 2
    )
    # A rasterized polygon can contain a corner-touch pocket: under 4-neighbour
    # topology it is an enclosed outside component, while its perimeter touches
    # the outer boundary at one degree-4 corner node.  It does not prevent a
    # deterministic four-macro partition when the two cutoff chains and the two
    # complete residual graph components remain unique.  Every face is retained.
    macro_resolvable = bool(
        mask_components == 1
        and len(full_components) == 1
        and len(unique_edges := {
            tuple(sorted((face.node1, face.node2))) for face in faces
        }) == len(faces)
        and len(west_components) == 1
        and len(east_components) == 1
        and len(residual_components) == 2
    )

    by_id = {face.face_id: face for face in faces}
    for face_id in west:
        by_id[face_id].macro_boundary = "West"
    for face_id in east:
        by_id[face_id].macro_boundary = "East"
    if macro_resolvable:
        component_means = [
            float(np.mean([by_id[face_id].midpoint_lat for face_id in component]))
            for component in residual_components
        ]
        north_index = int(np.argmax(component_means))
        for index, component in enumerate(residual_components):
            label = "North" if index == north_index else "South"
            for face_id in component:
                by_id[face_id].macro_boundary = label
    else:
        for face_id in residual:
            by_id[face_id].macro_boundary = "UnassignedArc"

    degree_anomaly_nodes = [node for node, degree in node_degrees.items() if degree != 2]
    hole_all = np.concatenate(hole_cells, axis=0) if hole_cells else np.empty((0, 2), dtype=int)
    topology = {
        "central_mask_components_4neighbor": mask_components,
        "central_mask_holes_4neighbor": holes,
        "full_boundary_graph_components": len(full_components),
        "boundary_nodes": len(node_degrees),
        "boundary_node_degree_min": min(node_degrees.values()),
        "boundary_node_degree_max": max(node_degrees.values()),
        "boundary_nodes_degree_not_2": sum(value != 2 for value in node_degrees.values()),
        "west_cutoff_face_count": len(west),
        "east_cutoff_face_count": len(east),
        "west_cutoff_components": len(west_components),
        "east_cutoff_components": len(east_components),
        "residual_arc_components": len(residual_components),
        "boundary_face_count": len(faces),
        "unique_boundary_edge_count": len(unique_edges),
        "enclosed_outside_cell_count": int(len(hole_all)),
        "enclosed_outside_centroid_lon": float(np.mean(lon[hole_all[:, 1]])) if len(hole_all) else np.nan,
        "enclosed_outside_centroid_lat": float(np.mean(lat[hole_all[:, 0]])) if len(hole_all) else np.nan,
        "boundary_degree_anomaly_nodes": ";".join(
            f"corner_i={node[0]},corner_j={node[1]},lat={lat_edges[node[0]]:.3f},lon={lon_edges[node[1]]:.3f},degree={node_degrees[node]}"
            for node in degree_anomaly_nodes
        ),
        "macro_geometry_strict_simple": strict_simple,
        "macro_partition_resolvable": macro_resolvable,
        "topology_handling": "retain every face; assign the two complete residual graph components by mean latitude",
    }
    return faces, topology

def face_frame(faces: list[Face]) -> pd.DataFrame:
    return pd.DataFrame([asdict(face) for face in faces])

def face_flux_monthly(
    moisture: xr.Dataset,
    faces: list[Face],
) -> tuple[np.ndarray, np.ndarray]:
    qx = np.asarray(moisture.Qx.values, float)
    qy = np.asarray(moisture.Qy.values, float)
    transport = np.full((qx.shape[0], len(faces)), np.nan, dtype=float)
    finite_pairs = np.ones(len(faces), dtype=bool)
    for column, face in enumerate(faces):
        if face.outside_i < 0 or face.outside_i >= qx.shape[1] or face.outside_j < 0 or face.outside_j >= qx.shape[2]:
            finite_pairs[column] = False
            continue
        if face.normal_x:
            inside = qx[:, face.inside_i, face.inside_j]
            outside = qx[:, face.outside_i, face.outside_j]
            q_normal = 0.5 * (inside + outside) * face.normal_x
        else:
            inside = qy[:, face.inside_i, face.inside_j]
            outside = qy[:, face.outside_i, face.outside_j]
            q_normal = 0.5 * (inside + outside) * face.normal_y
        finite_pairs[column] = bool(np.isfinite(inside).all() and np.isfinite(outside).all())
        transport[:, column] = -q_normal * face.length_m
    if not finite_pairs.all() or not np.isfinite(transport).all():
        bad = np.flatnonzero(~finite_pairs)
        raise RuntimeError(f"Boundary face pairs are incomplete; bad face columns={bad[:20].tolist()}")
    return transport, finite_pairs

def warm_annual(values: np.ndarray, times: np.ndarray) -> pd.Series:
    periods = pd.PeriodIndex(pd.to_datetime(times), freq="M")
    result: dict[int, float] = {}
    for year in YEARS:
        take = np.asarray([period.year == year and period.month in WARM_MONTHS for period in periods])
        subset = values[take]
        result[int(year)] = float(np.mean(subset)) if len(subset) == 5 and np.isfinite(subset).all() else np.nan
    series = pd.Series(result, dtype=float)
    if series.notna().sum() != 41:
        raise RuntimeError("Warm-season annual series is incomplete")
    return series

def annual_transport(moisture, faces):
    transport, _ = face_flux_monthly(moisture, faces)
    face_frame_local = face_frame(faces)
    annual_rows = []
    series_by_macro: dict[str, pd.Series] = {}
    for macro in ("West", "East", "North", "South"):
        take = face_frame_local.macro_boundary.eq(macro).to_numpy()
        monthly = transport[:, take].sum(axis=1)
        annual = warm_annual(monthly, moisture.time.values)
        series_by_macro[macro] = annual
        for year, value in annual.items():
            annual_rows.append({
                "year": int(year),
                "macro_boundary": macro,
                "transport_kg_s": float(value),
                "sign_convention": "positive=inward contribution; negative=outward contribution",
            })
    total = sum(series_by_macro.values())
    series_by_macro["Total"] = total
    for year, value in total.items():
        annual_rows.append({
            "year": int(year),
            "macro_boundary": "Total",
            "transport_kg_s": float(value),
            "sign_convention": "positive=closed-boundary net convergence",
        })
    annual_frame = pd.DataFrame(annual_rows)
    return annual_frame
