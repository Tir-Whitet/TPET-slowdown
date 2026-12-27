#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Figure 6 R3: restore the Stage050 boundary-budget composition under W2."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from paper_qc04_r3_common import *

# ============================================================
# Figure configuration
# ============================================================

STEM = "artF6_W2_v2"
WIDTH_MM, HEIGHT_MM = 170, 120

COLORS = {
    "West":  "#4F83C2",   # muted blue
    "East":  "#D65A6F",   # muted red
    "North": "#8A6BB8",   # muted purple
    "South": "#4FA9A3",   # muted teal
    "Total": "#2B2B2B",   # dark gray / black
}

ORDER = ("West", "East", "North", "South", "Total")
C1 = ("South", "West", "Total", "North")

# 统一外框几何参数：a/c 左齐，b/c 右齐，a/b 上下齐平
X_LEFT = 0.090
X_RIGHT = 0.895           # 右侧留出 ~0.105 空间给 panel (c) 尾标
BAR_RIGHT = X_RIGHT       # 若想让 b 右沿对齐尾标外缘，可改为 0.950

TOP_BOTTOM, TOP_HEIGHT = 0.675, 0.250

G_EXTENT = (79, 93, 26, 41)
G_ASPECT = 1 / math.cos(math.radians(33.5))
G_RATIO = G_ASPECT * (15 / 14)
G_WIDTH = TOP_HEIGHT * HEIGHT_MM / (G_RATIO * WIDTH_MM)

BAR_LEFT = 0.300
BAR_WIDTH = BAR_RIGHT - BAR_LEFT

C_LEFT = X_LEFT
C_WIDTH = X_RIGHT - X_LEFT
C2_BOTTOM, C2_HEIGHT = 0.130, 0.200
C1_BOTTOM, C1_HEIGHT = 0.365, 0.200

BAND_LEFT = 1997.0
BAND_RIGHT = 2002.0

XTICKS_C = (1985, 1990, 1995, 2000, 2005, 2010, 2015, 2020)

# ============================================================
# Helpers
# ============================================================

def style_common_axis(ax, grid=False):
    """Consistent axis style."""
    finish_axis(ax, grid=grid)
    ax.tick_params(length=2.5, width=0.6)

def draw_custom_transition_band(ax):
    ax.axvspan(
        BAND_LEFT,
        BAND_RIGHT,
        facecolor="#D9D9D9",
        edgecolor="none",
        alpha=0.38,
        zorder=0,
    )

def simplify_boundary_points(x, y, step=2):
    """Lightly simplify gridded boundary paths by decimation."""
    x = np.asarray(x)
    y = np.asarray(y)

    if len(x) <= step + 1:
        return x, y

    idx = np.arange(0, len(x), step)
    if idx[-1] != len(x) - 1:
        idx = np.r_[idx, len(x) - 1]

    return x[idx], y[idx]

def draw_boundary_lines(ax, geom: pd.DataFrame) -> None:
    """Draw macro-boundary lines with moderate emphasis and corrected ordering."""

    for name, group in geom.groupby("macro_boundary"):

        g = group.copy()

        if name == "South":
            g = g.sort_values(["midpoint_lon", "midpoint_lat"])
            x, y = simplify_boundary_points(
                g["midpoint_lon"].to_numpy(), g["midpoint_lat"].to_numpy(), step=4
            )
        elif name == "North":
            g = g.sort_values(["midpoint_lon", "midpoint_lat"])
            x, y = simplify_boundary_points(
                g["midpoint_lon"].to_numpy(), g["midpoint_lat"].to_numpy(), step=2
            )
        elif name in ("West", "East"):
            g = g.sort_values(["midpoint_lat", "midpoint_lon"])
            x, y = simplify_boundary_points(
                g["midpoint_lon"].to_numpy(), g["midpoint_lat"].to_numpy(), step=2
            )
        else:
            x = g["midpoint_lon"].to_numpy()
            y = g["midpoint_lat"].to_numpy()

        ax.plot(
            x, y, color="white", lw=2.6, alpha=0.82,
            solid_capstyle="round", zorder=7,
        )
        ax.plot(
            x, y, color=COLORS.get(name, "#777777"), lw=1.8, alpha=0.92,
            solid_capstyle="round", zorder=8,
        )

# ============================================================
# Main
# ============================================================

def main() -> None:

    setup_style()

    series = pd.read_csv(DATA / "04_F6_boundary_series.csv")
    trends = pd.read_csv(DATA / "04_F6_boundary_trends.csv")
    geom = pd.read_csv(DATA / "04_F6_boundary_geometry.csv")

    with xr.open_dataset(DATA / "tp_mask_025deg.nc") as source:
        mask = source.tp_mask.load()

    fig = plt.figure(figsize=(WIDTH_MM * MM, HEIGHT_MM * MM))

    ag = fig.add_axes([X_LEFT, TOP_BOTTOM, G_WIDTH, TOP_HEIGHT])
    ab = fig.add_axes([BAR_LEFT, TOP_BOTTOM, BAR_WIDTH, TOP_HEIGHT])
    a1 = fig.add_axes([C_LEFT, C1_BOTTOM, C_WIDTH, C1_HEIGHT])
    a2 = fig.add_axes([C_LEFT, C2_BOTTOM, C_WIDTH, C2_HEIGHT], sharex=a1)

    # ========================================================
    # Panel a: geometry / boundary map
    # ========================================================

    ag.pcolormesh(
        mask.lon,
        mask.lat,
        mask.where(mask.astype(bool)),
        cmap="Greys",
        vmin=0,
        vmax=4,
        shading="auto",
        alpha=0.12,
        rasterized=True,
    )

    ag.contour(
        mask.lon,
        mask.lat,
        mask,
        levels=[0.5],
        colors="#8B8B8B",
        linewidths=0.70,
    )

    draw_boundary_lines(ag, geom)

    ag.set_xlim(G_EXTENT[:2])
    ag.set_ylim(G_EXTENT[2:])
    ag.set_aspect(G_ASPECT, adjustable="box")

    # 锁定实际渲染框并严格同步 b、c 的对齐边界
    ag.set_anchor("W")
    ag.apply_aspect()
    pos_g = ag.get_position()
    ab.set_position([BAR_LEFT, pos_g.y0, BAR_RIGHT - BAR_LEFT, pos_g.height])
    a1.set_position([pos_g.x0, C1_BOTTOM, X_RIGHT - pos_g.x0, C1_HEIGHT])
    a2.set_position([pos_g.x0, C2_BOTTOM, X_RIGHT - pos_g.x0, C2_HEIGHT])

    ag.set_xticks((80, 85, 90))
    ag.set_yticks((30, 35, 40))
    ag.set_xticklabels(["80°E", "85°E", "90°E"])
    ag.set_yticklabels(["30°N", "35°N", "40°N"])

    style_common_axis(ag, grid=False)
    panel_label(ag, "a")

    for name, (x, y, label) in {
        "West":  (0.14, 0.53, "W"),
        "East":  (0.83, 0.50, "E"),
        "North": (0.50, 0.83, "N"),
        "South": (0.52, 0.14, "S"),
    }.items():
        ag.text(
            x, y, label,
            transform=ag.transAxes,
            color=COLORS[name],
            fontsize=7.8,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.72,
                "pad": 0.12,
            },
            zorder=20,
        )

    # ========================================================
    # Panel b: boundary Δslope bars
    # ========================================================

    w2 = trends[trends.scheme.eq("W2")]

    ols = (
        w2[w2.estimator.eq("OLS")]
        .set_index("boundary")
        .reindex(ORDER)
    )

    ts = (
        w2[w2.estimator.eq("Theil-Sen")]
        .set_index("boundary")
        .reindex(ORDER)
    )

    positions = np.arange(len(ORDER))[::-1]
    vals = ols.delta_slope.to_numpy() / 1e3

    ab.barh(
        positions,
        vals,
        color=[COLORS[x] for x in ORDER],
        alpha=0.68,
        height=0.56,
        edgecolor="none",
        zorder=2,
    )

    tv = ts.delta_slope.to_numpy() / 1e3
    low = ts.uncertainty_low.to_numpy() / 1e3
    high = ts.uncertainty_high.to_numpy() / 1e3

    ab.errorbar(
        tv,
        positions,
        xerr=np.vstack([tv - low, high - tv]),
        fmt="o",
        color="#202020",
        ms=3.2,
        capsize=2,
        lw=0.78,
        zorder=5,
    )

    ab.axvline(0, color="#666666", lw=0.65)

    ab.set(
        yticks=positions,
        yticklabels=ORDER,
        ylim=(-0.60, 4.72),
        xlabel="Boundary Δslope (10³ kg s⁻¹ yr⁻¹)",
    )

    style_common_axis(ab, grid=True)
    panel_label(ab, "b")

    # 抬高到误差棒和散点上方，避免遮挡 Theil-Sen 黑点
    for value, y in zip(vals, positions):
        ab.text(
            value + (12 if value >= 0 else -12),
            y + 0.14,
            f"{value:+.1f}",
            ha="left" if value >= 0 else "right",
            va="bottom",
            fontsize=6.6,
            color="#303030",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.72,
                "pad": 0.08,
            },
            zorder=10,
        )

    # ========================================================
    # Panel c: time series
    # ========================================================

    endpoints = {}

    for name, axis in [(x, a1) for x in C1] + [("East", a2)]:

        rows = (
            series[series.macro_boundary.eq(name)]
            .sort_values("year")
        )

        yy = rows.transport_kg_s.to_numpy() / 1e6

        segmented_line(
            axis,
            rows.year,
            yy,
            COLORS[name],
            lw=1.20 if name == "Total" else 0.92,
            alpha=0.84 if name == "Total" else 0.70,
        )

        fit_segment(
            axis,
            rows.year,
            yy,
            PRE,
            COLORS[name],
            lw=1.95 if name == "Total" else 1.65,
        )

        fit_segment(
            axis,
            rows.year,
            yy,
            POST,
            COLORS[name],
            lw=1.95 if name == "Total" else 1.65,
            ls=(0, (3, 2)),
        )

        endpoints[name] = (
            float(rows.year.iloc[-1]),
            float(yy[-1]),
        )

    # 上下两个子图各自只画一次过渡带，保证灰底深浅一致
    for axis, show in ((a1, False), (a2, True)):
        draw_custom_transition_band(axis)
        axis.axhline(0, color="#777777", lw=0.5)
        axis.set_xlim(1981.5, 2022.5)
        axis.set_xticks(XTICKS_C)
        axis.tick_params(labelbottom=show)
        style_common_axis(axis, grid=True)

    a1.set_ylim(0, 25)
    a1.set_yticks((0, 5, 10, 15, 20, 25))

    a2.set_ylim(-47, -18)
    a2.set_yticks((-45, -35, -25))
    a2.set_xlabel("Year")   # 与 Fig 3 保持一致，若不需要可直接删掉这行

    panel_label(a1, "c")

    offsets = {
        "South":  4,
        "West":  -4,
        "Total":  4,
        "North": -4,
        "East":   0,
    }

    for name in ORDER:
        axis = a2 if name == "East" else a1
        axis.annotate(
            name,
            xy=endpoints[name],
            xytext=(6, offsets[name]),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=7.1,
            color=COLORS[name],
            clip_on=False,
        )

    fig.text(
        0.024,
        (C2_BOTTOM + C1_BOTTOM + C1_HEIGHT) / 2,
        "Boundary transport (10⁶ kg s⁻¹)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=8.8,
    )

    save(fig, STEM)

    write_layout_qa(
        STEM,
        {
            "width_mm": WIDTH_MM,
            "height_mm": HEIGHT_MM,
            "stage050_layout_restored": True,
            "c1_height_fraction": C1_HEIGHT,
            "c2_height_fraction": C2_HEIGHT,
            "palette": "muted original-like",
            "panel_a_boundary_style": "line-based, simplified, moderately thickened",
            "panel_b_bar_alpha": 0.68,
            "panel_b_value_labels": "boxed and raised above errorbar",
            "panel_c_transition_band": [BAND_LEFT, BAND_RIGHT],
            "panel_c_xticks": list(XTICKS_C),
        },
    )

if __name__ == "__main__":
    main()