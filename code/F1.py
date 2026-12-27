#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Figure 1 R4: standalone rendering script.

(a) Tibetan Plateau elevation and study boundary
(b) Monthly precipitation and ET climatology
(c) PML2.2 annual ET climatology

Layout revision:
- Align the rendered top borders of panels (a) and (b), after applying
  the aspect constraint to panel (a).
- Make panels (b) and (c) more compact and stack them with a controlled gap.
- Keep the left and right borders of panels (b) and (c) aligned.
- Put all panel labels inside their respective axes.
- Use a compact two-row annual-share annotation in panel (b).
- Avoid the longitude/latitude tick-label collision in panel (c).
- Reduce the unused northern whitespace in panel (c).

No custom module imports.
"""

from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import FancyBboxPatch

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# 1. Paths
# ============================================================

from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = Path(os.environ.get("TPET_OUTPUT", ROOT / "build")).resolve()
FIG = OUT / "figures"
QA = OUT / "qa"
LOGS = OUT / "logs"
CONTEXT_PATH = DATA / "F01_validated_context.csv"
ET_PATH = DATA / "F01_core5_monthly_ET_climatology.csv"
PML_PATH = DATA / "F1_annual.nc"
TP_MASK_PATH = DATA / "tp_mask_025deg.nc"
OUT_DIR, QA_DIR = FIG, QA
OUT_STEM = "artF1_rev_annual"


# ============================================================
# 2. Figure configuration
# ============================================================

WIDTH_MM = 170
HEIGHT_MM = 96

# Panel (a): keep the original allocated position.
A_POS = [0.055, 0.295, 0.515, 0.610]

# Panels (b) and (c) share exactly the same horizontal boundaries.
RIGHT_X = 0.655
RIGHT_W = 0.320

# Panel (b) height; its top is aligned dynamically to the ACTUAL
# rendered top edge of panel (a), not to A_POS's allocated top.
B_HEIGHT = 0.245

# Vertical gap between panels (b) and (c).
BC_GAP = 0.038

# Panel (c) geographic extent.
C_XLIM = (70, 110)
C_YLIM = (25, 42)
C_MAP_ASPECT = 1 / np.cos(np.deg2rad(35))

# Colorbar positions.
# Raise panel (a)'s colorbar to reduce the excessive gap below the map.
A_CBAR_POS = [0.095, 0.255, 0.440, 0.022]

# Panel (c)'s colorbar is positioned dynamically from the final axes box.
C_CBAR_X = RIGHT_X + 0.020
C_CBAR_W = RIGHT_W - 0.040
C_CBAR_H = 0.014
C_CBAR_GAP = 0.055

MAP_EXTENT = (70, 108, 25, 42)

FRAME_COLOR = "#30363B"
FRAME_WIDTH = 0.72
TEXT_COLOR = "#252A2E"

OCEAN_COLOR = "#EAF2F4"
P_COLOR = "#AFC9D6"
ET_MEDIAN_COLOR = "#273746"

ELEVATION_COLORS = [
    (0.00, "#D8E7DB"),
    (0.20, "#ABCBB6"),
    (0.42, "#E5D7A9"),
    (0.64, "#C7A47E"),
    (0.82, "#9D8075"),
    (0.93, "#93A0AB"),
    (1.00, "#EEF3F5"),
]

PRODUCT_COLORS = [
    "#D48759",
    "#7B73B8",
    "#4CA7A0",
    "#D47C9C",
    "#7896D1",
    "#B69A46",
]


# ============================================================
# 3. Global style
# ============================================================

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.4,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.8,
    "axes.linewidth": FRAME_WIDTH,
    "xtick.major.width": 0.62,
    "ytick.major.width": 0.62,
    "xtick.major.size": 2.9,
    "ytick.major.size": 2.9,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


# ============================================================
# 4. Common helpers
# ============================================================

def full_frame(ax):
    """Use consistent four-sided frames."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(FRAME_WIDTH)
        spine.set_color(FRAME_COLOR)

    ax.tick_params(
        direction="in",
        top=True,
        right=True,
        width=0.66,
    )


def add_panel_label(ax, label, x=0.014, y=0.982):
    """Place panel labels inside the top-left corner."""
    ax.text(
        x,
        y,
        f"({label})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.2,
        fontweight="bold",
        color=TEXT_COLOR,
        clip_on=True,
        zorder=100,
    )


def load_tp_mask():
    with xr.open_dataset(TP_MASK_PATH) as ds:
        mask = ds["tp_mask"]
        return (
            mask.lon.values,
            mask.lat.values,
            mask.values.astype(bool),
        )


def nearest_mask(lon, lat, mask_coords):
    """Map regular high-resolution coordinates to the TP mask."""
    mlon, mlat, mask = mask_coords

    dlon = float(np.median(np.diff(mlon)))
    dlat = float(np.median(np.diff(mlat)))

    ix = np.rint((lon - mlon[0]) / dlon).astype(int)
    iy = np.rint((lat - mlat[0]) / dlat).astype(int)

    valid_x = (ix >= 0) & (ix < len(mlon))
    valid_y = (iy >= 0) & (iy < len(mlat))

    inside = mask[
        np.ix_(
            np.clip(iy, 0, len(mlat) - 1),
            np.clip(ix, 0, len(mlon) - 1),
        )
    ]

    return inside & valid_y[:, None] & valid_x[None, :]


# ============================================================
# 5. Panel (a): elevation map
# ============================================================

def draw_topography(fig, ax, context, mask_coords):

    elevation = context[
        context["record_type"].eq("elevation_background")
    ]

    pivot = (
        elevation.pivot(
            index="lat",
            columns="lon",
            values="elevation_m",
        )
        .sort_index()
        .sort_index(axis=1)
    )

    lon = pivot.columns.to_numpy(dtype=float)
    lat = pivot.index.to_numpy(dtype=float)
    km = pivot.to_numpy(dtype=float) / 1000.0

    cmap = LinearSegmentedColormap.from_list(
        "quiet_terrain",
        ELEVATION_COLORS,
    )

    norm = Normalize(0, 6.5)

    rgba = cmap(norm(np.nan_to_num(km, nan=0.0)))
    inside = nearest_mask(lon, lat, mask_coords)

    land = np.isfinite(km) & (km >= 0)
    outside_land = land & (~inside)

    # Subdued relief outside the locked TP mask.
    rgba[outside_land, :3] = (
        0.60 * rgba[outside_land, :3] + 0.40
    )

    # Sea and missing cells.
    rgba[np.isfinite(km) & (km < 0), :3] = (
        mpl.colors.to_rgb(OCEAN_COLOR)
    )
    rgba[~np.isfinite(km), :3] = 1.0

    ax.imshow(
        rgba,
        extent=(
            lon.min(), lon.max(),
            lat.min(), lat.max(),
        ),
        origin="lower",
        interpolation="nearest",
        zorder=0,
        rasterized=True,
    )

    # TP boundary.
    boundaries = context[
        context["record_type"].eq("tp_boundary")
    ]

    for _, segment in boundaries.groupby("segment_id"):
        segment = segment.sort_values("vertex_order")

        ax.plot(
            segment["lon"],
            segment["lat"],
            color="#3C3A36",
            lw=0.85,
            zorder=3,
        )

    west, east, south, north = MAP_EXTENT

    ax.set(
        xlim=(west, east),
        ylim=(south, north),
        xticks=[70, 80, 90, 100],
        yticks=[25, 30, 35, 40],
        xticklabels=["70°E", "80°E", "90°E", "100°E"],
        yticklabels=["25°N", "30°N", "35°N", "40°N"],
    )

    ax.set_aspect(
        1 / np.cos(np.deg2rad((south + north) / 2)),
        adjustable="box",
    )

    ax.tick_params(
        direction="in",
        top=True,
        right=True,
        length=3,
        pad=3,
    )

    ax.get_xticklabels()[0].set_ha("left")

    full_frame(ax)

    # Elevation colorbar.
    cax = fig.add_axes(A_CBAR_POS)

    cb = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        orientation="horizontal",
        extend="max",
        extendfrac=0.055,
    )

    cb.set_ticks([0, 2, 4, 6])

    cb.set_label(
        "Elevation (km)",
        fontsize=7.7,
        labelpad=2.5,
    )

    cb.ax.tick_params(
        labelsize=6.8,
        length=2.5,
        direction="in",
        pad=2.5,
    )

    cb.outline.set_linewidth(0.58)


# ============================================================
# 6. Panel (b): monthly P and ET climatology
# ============================================================

def draw_season(ax, context, et):

    p = (
        context[
            context["record_type"].eq("monthly_P_product")
        ]
        .sort_values("month")
    )

    center = (
        et[
            et["series_type"].eq("core5_summary")
        ]
        .sort_values("month")
    )

    if len(p) != 12 or len(center) != 12:
        raise AssertionError(
            "Expected 12 monthly P and ET values"
        )

    # MJJAS shading.
    ax.axvspan(
        4.5,
        9.5,
        color="#F3EAD5",
        alpha=0.72,
        zorder=0,
    )

    # Precipitation.
    ax.bar(
        p["month"],
        p["value_mm_month"],
        width=0.72,
        color=P_COLOR,
        edgecolor="none",
        label="P",
        zorder=2,
    )

    # Individual ET products.
    products = sorted(
        et.loc[
            et["series_type"].eq("product"),
            "product",
        ].dropna().unique()
    )

    product_colors = {
        name: color
        for name, color in zip(products, PRODUCT_COLORS)
    }

    for name, group in et[
        et["series_type"].eq("product")
    ].groupby("product"):

        group = group.sort_values("month")

        ax.plot(
            group["month"],
            group["value_mm_month"],
            color=product_colors.get(name, "#8A8A8A"),
            lw=0.82,
            alpha=0.80,
            zorder=3,
        )

    # Core-five median ET.
    ax.plot(
        center["month"],
        center["value_mm_month"],
        color=ET_MEDIAN_COLOR,
        lw=1.75,
        label="ET median",
        zorder=4,
    )

    p_share = float(p["warmseason_fraction"].iloc[0])
    et_share = float(center["warmseason_fraction"].iloc[0])

    # MJJAS annotation.
    ax.text(
        7.0,
        138,
        "MJJAS",
        ha="center",
        va="top",
        fontsize=7.4,
        fontweight="bold",
        color="#8A6A3F",
        zorder=5,
    )

    # --------------------------------------------------------
    # Compact annual-share box.
    # Two rows only; the second row contains both percentages.
    # Placed in the upper-right region where monthly values are low.
    # --------------------------------------------------------

    box_x, box_y = 0.625, 0.635
    box_w, box_h = 0.325, 0.225

    box = FancyBboxPatch(
        (box_x, box_y),
        box_w,
        box_h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        transform=ax.transAxes,
        linewidth=0.75,
        edgecolor="#333333",
        facecolor="white",
        zorder=6,
        clip_on=True,
    )

    ax.add_patch(box)

    ax.text(
        box_x + box_w / 2,
        box_y + box_h * 0.70,
        "Annual share",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6.2,
        color="#555555",
        zorder=7,
    )

    ax.text(
        box_x + box_w / 2,
        box_y + box_h * 0.29,
        f"P {p_share:.0%}  ET {et_share:.0%}",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=6.8,
        color="#2E2E2E",
        zorder=7,
    )

    # --------------------------------------------------------
    # Axes
    # --------------------------------------------------------

    ax.set(
        xlim=(0.5, 12.5),
        ylim=(0, 145),
        xticks=np.arange(1, 13),
        yticks=[0, 40, 80, 120],
    )

    ax.set_ylabel(
        "P and ET (mm)",
        fontsize=7.2,
        labelpad=3,
    )

    ax.grid(
        axis="y",
        color="#E2E2E0",
        lw=0.38,
        zorder=0,
    )

    ax.set_axisbelow(True)

    ax.tick_params(
        direction="in",
        length=2.8,
        top=True,
        right=True,
    )

    # Legend below the panel label.
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.005, 0.900),
        ncol=1,
        labelspacing=0.18,
        handlelength=1.4,
        borderaxespad=0.1,
        frameon=False,
    )

    full_frame(ax)

    return p_share, et_share


# ============================================================
# 7. Panel (c): PML2.2 annual ET climatology
# ============================================================

def pml_climatology():
    with xr.open_dataset(PML_PATH) as ds:
        return ds["ET"].load()

def draw_pml_panel(fig, ax, context):

    field = pml_climatology()

    finite = field.values[np.isfinite(field.values)]

    if finite.size == 0:
        raise ValueError("PML climatology contains no valid TP values")

    vmin, vmax = np.nanpercentile(finite, [2, 98])

    cmap = LinearSegmentedColormap.from_list(
        "quiet_et",
        [
            "#F4F5F2",
            "#D8E4DC",
            "#A9C8BD",
            "#6F9E9A",
            "#3E6F79",
        ],
    )

    mesh = ax.pcolormesh(
        field.lon,
        field.lat,
        field.values,
        cmap=cmap,
        norm=Normalize(
            vmin=float(vmin),
            vmax=float(vmax),
        ),
        shading="auto",
        rasterized=True,
    )

    # TP boundary.
    boundaries = context[
        context["record_type"].eq("tp_boundary")
    ]

    for _, segment in boundaries.groupby("segment_id"):

        segment = segment.sort_values("vertex_order")

        ax.plot(
            segment["lon"],
            segment["lat"],
            color="#3C4143",
            lw=0.78,
            zorder=3,
        )

    ax.set(
        xlim=C_XLIM,
        ylim=C_YLIM,
        xticks=[70, 90, 110],
        yticks=[30, 35, 40],
        xticklabels=["70°E", "90°E", "110°E"],
        yticklabels=["30°N", "35°N", "40°N"],
    )

    ax.set_aspect(
        C_MAP_ASPECT,
        adjustable="box",
    )

    # Keep longitude labels inside the bottom edge, but latitude
    # labels outside the left edge. This avoids the 25°N / 70°E
    # collision caused by moving both axes' labels inward.
    ax.tick_params(
        axis="both",
        direction="in",
        top=True,
        right=True,
        labelsize=6.8,
    )

    # Longitude labels outside the bottom frame; latitude labels outside left.
    ax.tick_params(axis="x", pad=3.0)
    ax.tick_params(axis="y", pad=2)

    # Compact variable label inside the upper-right corner.
    ax.text(
        0.975,
        0.965,
        "ET",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        color="#30363B",
        zorder=12,
    )

    full_frame(ax)

    # Draw once so the final aspect-constrained axes box is available.
    fig.canvas.draw()
    c_box = ax.get_position()

    # Place the colorbar relative to the actual panel-c border.
    cax_y = c_box.y0 - C_CBAR_GAP - C_CBAR_H
    cax = fig.add_axes([
        C_CBAR_X,
        cax_y,
        C_CBAR_W,
        C_CBAR_H,
    ])

    cb = fig.colorbar(
        mesh,
        cax=cax,
        orientation="horizontal",
        extend="both",
        extendfrac=0.035,
    )

    cb.ax.tick_params(
        labelsize=6.8,
        length=2.4,
        direction="in",
        pad=1.5,
    )

    cb.outline.set_linewidth(0.58)

    # Units beside the colorbar, rather than underneath it.
    cb.ax.text(
        1.04,
        0.50,
        "mm yr⁻¹",
        transform=cb.ax.transAxes,
        ha="left",
        va="center",
        fontsize=7.2,
        color=TEXT_COLOR,
    )

    return {
        "vmin": float(vmin),
        "vmax": float(vmax),
    }


# ============================================================
# 8. Main
# ============================================================

def main():

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    for path in (
        CONTEXT_PATH,
        ET_PATH,
        PML_PATH,
        TP_MASK_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    print("[1/4] Loading source data...")

    context = pd.read_csv(
        CONTEXT_PATH,
        low_memory=False,
    )

    et = pd.read_csv(ET_PATH)
    mask_coords = load_tp_mask()

    print("[2/4] Creating figure...")

    fig = plt.figure(
        figsize=(
            WIDTH_MM / 25.4,
            HEIGHT_MM / 25.4,
        )
    )

    # --------------------------------------------------------
    # Panel (a)
    # --------------------------------------------------------

    ax_a = fig.add_axes(A_POS)

    # --------------------------------------------------------
    # Panel (b): temporary position; final y-position is set
    # only after the actual panel-a box has been rendered.
    # --------------------------------------------------------

    ax_b = fig.add_axes([
        RIGHT_X,
        0.50,
        RIGHT_W,
        B_HEIGHT,
    ])

    print("[3/4] Drawing panels...")

    draw_topography(
        fig,
        ax_a,
        context,
        mask_coords,
    )

    p_share, et_share = draw_season(
        ax_b,
        context,
        et,
    )

    # --------------------------------------------------------
    # Critical geometry correction:
    # set_aspect(adjustable="box") changes panel (a)'s actual
    # axes box. Align panel (b) to that rendered top edge.
    # --------------------------------------------------------

    fig.canvas.draw()

    a_box = ax_a.get_position().frozen()

    b_bottom = a_box.y1 - B_HEIGHT

    ax_b.set_position([
        RIGHT_X,
        b_bottom,
        RIGHT_W,
        B_HEIGHT,
    ])

    # --------------------------------------------------------
    # Panel (c): calculate height from the geographic aspect
    # and stack it under panel (b) with a fixed gap.
    # --------------------------------------------------------

    c_map_box_aspect = (
        (C_XLIM[1] - C_XLIM[0])
        / (
            (C_YLIM[1] - C_YLIM[0])
            * C_MAP_ASPECT
        )
    )

    c_height = (
        RIGHT_W
        * fig.get_figwidth()
        / fig.get_figheight()
        / c_map_box_aspect
    )

    c_bottom = b_bottom - BC_GAP - c_height

    ax_c = fig.add_axes([
        RIGHT_X,
        c_bottom,
        RIGHT_W,
        c_height,
    ])

    limits = draw_pml_panel(
        fig,
        ax_c,
        context,
    )

    # --------------------------------------------------------
    # Unified panel labels
    # --------------------------------------------------------

    full_frame(ax_a)
    full_frame(ax_b)
    full_frame(ax_c)

    add_panel_label(ax_a, "a")
    add_panel_label(ax_b, "b")
    add_panel_label(ax_c, "c", x=0.022, y=0.965)

    fig.canvas.draw()

    # --------------------------------------------------------
    # Alignment diagnostics
    # --------------------------------------------------------

    a_box = ax_a.get_position()
    b_box = ax_b.get_position()
    c_box = ax_c.get_position()

    def to_points_x(delta):
        return abs(delta) * fig.get_figwidth() * 72

    def to_points_y(delta):
        return abs(delta) * fig.get_figheight() * 72

    ab_top_delta_pt = to_points_y(a_box.y1 - b_box.y1)

    bc_left_delta_pt = to_points_x(b_box.x0 - c_box.x0)
    bc_right_delta_pt = to_points_x(b_box.x1 - c_box.x1)

    bc_gap_pt = to_points_y(b_box.y0 - c_box.y1)

    print(
        f"  a/b top-edge difference:  {ab_top_delta_pt:.3f} pt"
    )
    print(
        f"  b/c left-edge difference: {bc_left_delta_pt:.3f} pt"
    )
    print(
        f"  b/c right-edge difference:{bc_right_delta_pt:.3f} pt"
    )
    print(
        f"  b/c vertical gap:         {bc_gap_pt:.3f} pt"
    )

    if ab_top_delta_pt > 1.5:
        raise AssertionError(
            f"Panel a/b top alignment failed: {ab_top_delta_pt:.3f} pt"
        )

    if max(bc_left_delta_pt, bc_right_delta_pt) > 1.5:
        raise AssertionError(
            "Panel b/c horizontal alignment failed: "
            f"left={bc_left_delta_pt:.3f} pt, "
            f"right={bc_right_delta_pt:.3f} pt"
        )

    print("[4/4] Exporting PNG / PDF / SVG...")

    outputs = {
        "png": OUT_DIR / f"{OUT_STEM}.png",
        "pdf": OUT_DIR / f"{OUT_STEM}.pdf",
        "svg": OUT_DIR / f"{OUT_STEM}.svg",
    }

    for suffix, path in outputs.items():

        kwargs = {
            "bbox_inches": "tight",
            "pad_inches": 0.035,
        }

        if suffix == "png":
            kwargs["dpi"] = 300

        fig.savefig(path, **kwargs)

        print(f"  Saved: {path}")

    plt.close(fig)

    print("\nF1 rendering completed.")
    print(f"P warm-season fraction:  {p_share:.1%}")
    print(f"ET warm-season fraction: {et_share:.1%}")
    print(
        f"PML annual color range: {limits['vmin']:.2f}–{limits['vmax']:.2f}"
    )


if __name__ == "__main__":
    main()
