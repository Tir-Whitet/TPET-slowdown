"""Selected publication calculations from 0340_boundary_localization_and_qtrend_field.py."""
from __future__ import annotations
import os, logging
from typing import Any, Iterable, Sequence, Mapping, Callable
from pathlib import Path

from collections import defaultdict

import numpy as np

import pandas as pd

MACROS = ("West", "East", "North", "South")

def node_tuple(row: pd.Series, which: int) -> tuple[int, int]:
    return (int(row[f"node{which}_i"]), int(row[f"node{which}_j"]))

def order_macro_edges(block: pd.DataFrame, macro: str) -> list[int]:
    """Return a deterministic Euler edge trail with the locked orientation.

    The South component contains the retained Task-033 corner-touch pocket.
    Its degree-4 junction remains Eulerian; the trail visits every real face
    exactly once without filling the pocket or creating a new transect.
    """
    adjacency: dict[tuple[int, int], list[tuple[int, tuple[int, int]]]] = defaultdict(list)
    row_by_id = block.set_index("face_id")
    for _, row in block.iterrows():
        edge = int(row.face_id)
        n1, n2 = node_tuple(row, 1), node_tuple(row, 2)
        adjacency[n1].append((edge, n2))
        adjacency[n2].append((edge, n1))
    odd = [node for node, entries in adjacency.items() if len(entries) % 2 == 1]
    if len(odd) != 2:
        raise RuntimeError(f"{macro}: expected two Euler endpoints, found {len(odd)}")

    def node_lonlat(node: tuple[int, int]) -> tuple[float, float]:
        incident = [row_by_id.loc[edge] for edge, _ in adjacency[node]]
        # Endpoint coordinates are reconstructed from incident face geometry.
        lons, lats = [], []
        for row in incident:
            if row.side in ("W", "E"):
                lons.append(float(row.midpoint_lon))
                half = 0.125
                lats.extend([float(row.midpoint_lat) - half, float(row.midpoint_lat) + half])
            else:
                lats.append(float(row.midpoint_lat))
                half = 0.125
                lons.extend([float(row.midpoint_lon) - half, float(row.midpoint_lon) + half])
        return (float(np.mean(lons)), float(np.mean(lats)))

    endpoint_coords = {node: node_lonlat(node) for node in odd}
    if macro in ("West", "East"):
        start = min(odd, key=lambda node: (endpoint_coords[node][1], endpoint_coords[node][0]))
    else:
        start = min(odd, key=lambda node: (endpoint_coords[node][0], endpoint_coords[node][1]))

    for node in adjacency:
        adjacency[node].sort(key=lambda pair: pair[0], reverse=True)
    used: set[int] = set()
    node_stack = [start]
    edge_stack: list[int] = []
    circuit: list[int] = []
    while node_stack:
        node = node_stack[-1]
        while adjacency[node] and adjacency[node][-1][0] in used:
            adjacency[node].pop()
        if adjacency[node]:
            edge, neighbour = adjacency[node].pop()
            if edge in used:
                continue
            used.add(edge)
            node_stack.append(neighbour)
            edge_stack.append(edge)
        else:
            node_stack.pop()
            if edge_stack:
                circuit.append(edge_stack.pop())
    order = circuit[::-1]
    if len(order) != len(block) or set(order) != set(block.face_id.astype(int)):
        raise RuntimeError(f"{macro}: Euler ordering did not retain every face")
    return order

def add_ordering(face_inventory: pd.DataFrame) -> pd.DataFrame:
    ordered_blocks = []
    for macro in MACROS:
        block = face_inventory[face_inventory.macro_boundary == macro].copy()
        order = order_macro_edges(block, macro)
        index = {face_id: position for position, face_id in enumerate(order)}
        block["order_index"] = block.face_id.map(index).astype(int)
        block = block.sort_values("order_index")
        length = block.length_m.to_numpy(float)
        block["along_distance_midpoint_m"] = np.cumsum(length) - length / 2.0
        block["along_distance_midpoint_km"] = block.along_distance_midpoint_m / 1000.0
        block["macro_length_m"] = float(length.sum())
        block["ordering_direction"] = "south_to_north" if macro in ("West", "East") else "west_to_east"
        block["ordering_method"] = "deterministic Euler edge trail; retained corner-touch pocket"
        ordered_blocks.append(block)
    output = pd.concat(ordered_blocks, ignore_index=True)
    if len(output) != 164 or output.face_id.nunique() != 164:
        raise RuntimeError("Ordered inventory does not retain 164 unique faces")
    return output

