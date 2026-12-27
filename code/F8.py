
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Figure 8 R3: Central-region circulation and East dynamic association.

Layout:
- Panels (a,b): original-style circulation maps with Central region outline.
- Panels (c,d): current-style time series and scatter association.
- No transition band or breakpoint line in panel (c).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from paper_qc04_r3_common import *


# ============================================================
# Configuration
# ============================================================

STEM = "artF8_W2"
WIDTH_MM, HEIGHT_MM = 170, 120

EXTENT = (50, 130, 15, 55)
CENTRAL_LON = (82, 90)

U_COLOR = "#3B6FB6"
D_COLOR = "#D1495B"
EAST_COLOR = "#D1495B"

ASSOC = DATA / "F8_regression.nc"

# Maps
MAP_POS = (
    (.055, .602, .415, .350),
    (.535, .602, .415, .350),
)

CB_POS = (
    (.115, .515, .295, .012),
    (.595, .515, .295, .012),
)

# Time series: align left edge with panel (a)
TIME_POS = (.055, .075, .500, .335)

# Scatter: preserve square physical dimensions and align
# right edge with panel (b)
SCATTER_H = TIME_POS[3]
SCATTER_W = SCATTER_H * HEIGHT_MM / WIDTH_MM
SCATTER_POS = (
    MAP_POS[1][0] + MAP_POS[1][2] - SCATTER_W,
    TIME_POS[1],
    SCATTER_W,
    SCATTER_H,
)


# ============================================================
# Helpers
# ============================================================

def zscore(x):
    a = np.asarray(x, dtype=float)
    return (a - np.nanmean(a)) / np.nanstd(a, ddof=1)


def draw_map(
    ax,
    cax,
    shade,
    u,
    v,
    letter,
    colorbar_label,
    quiver_unit,
    mask,
    geom,
):
    west, east, south, north = EXTENT

    # --------------------------------------------------------
    # Select map extent
    # --------------------------------------------------------

    shade = shade.sel(
        lon=slice(west, east),
        lat=slice(south, north),
    )

    u = u.sel(
        lon=slice(west, east),
        lat=slice(south, north),
    )

    v = v.sel(
        lon=slice(west, east),
        lat=slice(south, north),
    )

    limit = float(
        np.nanpercentile(np.abs(shade.values), 98)
    )

    mesh = ax.pcolormesh(
        shade.lon,
        shade.lat,
        shade,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(
            vmin=-limit,
            vcenter=0,
            vmax=limit,
        ),
        shading="auto",
        rasterized=True,
        zorder=1,
    )

    # --------------------------------------------------------
    # Wind vectors: slightly thinner than previous version
    # --------------------------------------------------------

    stride = 12

    mag = np.hypot(u.values, v.values)
    ref = float(np.nanpercentile(mag, 92))

    scale = max(ref, 1e-12) / 0.14

    q = ax.quiver(
        u.lon.values[::stride],
        u.lat.values[::stride],
        u.values[::stride, ::stride],
        v.values[::stride, ::stride],
        color="#263238",
        alpha=0.85,
        angles="xy",
        scale_units="inches",
        scale=scale,
        width=0.0019,
        headwidth=3.1,
        headlength=3.7,
        headaxislength=3.2,
        zorder=8,
    )

    qk = ax.quiverkey(
        q,
        X=0.08,
        Y=0.075,
        U=ref,
        label=f"{ref:.2g} {quiver_unit}",
        labelpos="E",
        coordinates="axes",
        fontproperties={"size": 5.8},
    )

    qk.text.set_bbox({
        "facecolor": "white",
        "alpha": 0.86,
        "edgecolor": "none",
        "pad": 0.6,
    })

    # --------------------------------------------------------
    # Tibetan Plateau outline
    # --------------------------------------------------------

    map_mask = mask.sel(
        lon=slice(west, east),
        lat=slice(south, north),
    ).fillna(0)

    ax.contour(
        map_mask.lon,
        map_mask.lat,
        map_mask,
        levels=[0.5],
        colors="#333333",
        linewidths=0.82,
        zorder=9,
    )

    # --------------------------------------------------------
    # Central region outline
    #
    # Central = TP land intersected with 82–90 E.
    # Draw a dark underlay and a thinner white foreground
    # to reproduce the original map appearance.
    # --------------------------------------------------------

    # central_mask = (
    #     (map_mask > 0.5)
    #     & (map_mask.lon >= CENTRAL_LON[0])
    #     & (map_mask.lon <= CENTRAL_LON[1])
    # ).astype(float)

    # ax.contour(
    #     central_mask.lon,
    #     central_mask.lat,
    #     central_mask,
    #     levels=[0.5],
    #     colors="#555555",
    #     linewidths=2.0,
    #     zorder=10,
    # )

    # ax.contour(
    #     central_mask.lon,
    #     central_mask.lat,
    #     central_mask,
    #     levels=[0.5],
    #     colors="#F5F5F5",
    #     linewidths=1.15,
    #     zorder=11,
    # )

    # # Central label
    # ax.text(
    #     86.0,
    #     33.0,
    #     "Central",
    #     ha="center",
    #     va="center",
    #     fontsize=6.5,
    #     color="#666666",
    #     bbox={
    #         "facecolor": "white",
    #         "alpha": 0.78,
    #         "edgecolor": "#D0D0D0",
    #         "boxstyle": "round,pad=0.18",
    #     },
    #     zorder=12,
    # )

    # --------------------------------------------------------
# Central region outline
#
# Central = TP land intersected with 82–90 E.
# Use a single gray outline, closer to the original figure.
# --------------------------------------------------------

    central_mask = (
        (map_mask > 0.5)
        & (map_mask.lon >= CENTRAL_LON[0])
        & (map_mask.lon <= CENTRAL_LON[1])
    ).astype(float)

    ax.contour(
        central_mask.lon,
        central_mask.lat,
        central_mask,
        levels=[0.5],
        # colors="#9A9A9A",
        colors = "#A6A6A6",
        linewidths=1.45,
        zorder=10,
    )

    # --------------------------------------------------------
    # East boundary: use a thin connected line instead of
    # dense scatter markers.
    # --------------------------------------------------------

    # --------------------------------------------------------
# East boundary: slightly thicker red line
# --------------------------------------------------------

    east_faces = (
        geom[geom.macro_boundary.eq("East")]
        .sort_values("midpoint_lat")
    )

    ax.plot(
        east_faces.midpoint_lon,
        east_faces.midpoint_lat,
        color=EAST_COLOR,
        linewidth=2.25,
        solid_capstyle="round",
        zorder=12,
    )

    # Central label: draw after the East boundary so the text
# stays visible above the red line.
    ax.text(
        86.0,
        33.0,
        "Central",
        ha="center",
        va="center",
        fontsize=6.5,
        color="#666666",
        bbox={
            "facecolor": "white",
            "alpha": 0.74,
            "edgecolor": "#C8C8C8",
            "boxstyle": "round,pad=0.18",
        },
        zorder=15,
    )

    # --------------------------------------------------------
    # Map axes
    # --------------------------------------------------------

    ax.set_xlim(west, east)
    ax.set_ylim(south, north)

    ax.set_xticks((60, 80, 100, 120))
    ax.set_yticks((20, 30, 40, 50))

    ax.set_xticklabels(
        ["60°E", "80°E", "100°E", "120°E"]
    )

    ax.set_yticklabels(
        ["20°N", "30°N", "40°N", "50°N"]
    )

    finish_axis(ax)
    panel_label(ax, letter)

    # --------------------------------------------------------
    # Colorbar
    # --------------------------------------------------------

    cb = ax.figure.colorbar(
    mesh,
    cax=cax,
    orientation="horizontal",
    ticks=(-limit, 0, limit),
    )   

    cb.set_label(
        colorbar_label,
        fontsize=7.7,
        labelpad=3,
    )

    cb.ax.tick_params(
        direction="in",
        labelsize=6.8,
        length=2.2,
        pad=1.8,
    )


# ============================================================
# Main
# ============================================================

def main() -> None:

    setup_style()

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    with xr.open_dataset(
        DATA / "04_F8_500hPa_W2_trend_maps.nc"
    ) as src:
        trend = src.load()

    with xr.open_dataset(ASSOC) as src:
        assoc = src.sel(level=500).load()

    bridge = pd.read_csv(
        DATA / "04_F8_bridge_series.csv"
    )

    geom = pd.read_csv(
        DATA / "04_F6_boundary_geometry.csv"
    )

    with xr.open_dataset(
        DATA / "tp_mask_025deg.nc"
    ) as src:
        mask = src.tp_mask.load()

    # --------------------------------------------------------
    # Figure and axes
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(WIDTH_MM * MM, HEIGHT_MM * MM)
    )

    a = fig.add_axes(MAP_POS[0])
    b = fig.add_axes(MAP_POS[1])

    ca = fig.add_axes(CB_POS[0])
    cb = fig.add_axes(CB_POS[1])

    c = fig.add_axes(TIME_POS)
    d = fig.add_axes(SCATTER_POS)

    # --------------------------------------------------------
    # Panels a and b: circulation maps
    # --------------------------------------------------------

    draw_map(
        a,
        ca,
        trend.Z_delta_slope,
        trend.u_delta_slope,
        trend.v_delta_slope,
        "a",
        "Z Δslope (m yr⁻¹)",
        "m s⁻¹ yr⁻¹",
        mask,
        geom,
    )

    draw_map(
        b,
        cb,
        assoc.Z_regression_per_East_dynamic_SD,
        assoc.u_regression_per_East_dynamic_SD,
        assoc.v_regression_per_East_dynamic_SD,
        "b",
        "Z regression (m SD⁻¹)",
        "m s⁻¹ SD⁻¹",
        mask,
        geom,
    )

    # --------------------------------------------------------
    # Panel c: standardized time series
    # No transition band or breakpoint line.
    # --------------------------------------------------------

    uz = zscore(bridge.U500_TP)
    dz = zscore(bridge.East_dynamic)

    # Raw series
    c.plot(
        bridge.year,
        uz,
        color=U_COLOR,
        lw=0.72,
        alpha=0.27,
    )

    c.plot(
        bridge.year,
        dz,
        color=D_COLOR,
        lw=0.72,
        alpha=0.27,
    )

    # Centered 9-year means
    c.plot(
        bridge.year,
        bridge.U500_TP_standardized_centered_9yr,
        color=U_COLOR,
        lw=1.95,
    )

    c.plot(
        bridge.year,
        bridge.East_dynamic_standardized_centered_9yr,
        color=D_COLOR,
        lw=1.95,
    )

    c.axhline(
        0,
        color="#777777",
        lw=0.55,
    )

    c.set(
        xlim=(1981.5, 2022.5),
        xticks=(1982, 1990, 2000, 2010, 2022),
        xlabel="Year",
        ylabel="Standardized anomaly",
    )

    finish_axis(c)
    panel_label(c, "c")

    # Two-level legend
    leg1 = c.legend(
        [
            Line2D([0], [0], color=U_COLOR, lw=1.7),
            Line2D([0], [0], color=D_COLOR, lw=1.7),
        ],
        ["U500", "East qV-dyn."],
        ncol=2,
        loc="upper right",
        frameon=False,
    )

    c.add_artist(leg1)

    c.legend(
        [
            Line2D(
                [0], [0],
                color="#777777",
                lw=0.9,
                alpha=0.35,
            ),
            Line2D(
                [0], [0],
                color="#777777",
                lw=1.9,
            ),
        ],
        ["Raw", "9-yr mean"],
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(0.995, 0.915),
        frameon=False,
    )

    # --------------------------------------------------------
    # Panel d: overall association
    # --------------------------------------------------------

    years = bridge.year.to_numpy()

    pre = years <= 1997

    excluded = (
        (years >= 1998)
        & (years <= 2001)
    )

    post = years >= 2002

    d.scatter(
        uz[pre],
        dz[pre],
        s=16,
        color=PRE_COLOR,
        alpha=0.76,
        label="1982–1997",
    )

    d.scatter(
        uz[excluded],
        dz[excluded],
        s=16,
        color="#8F8F8F",
        alpha=0.68,
        label="1998–2001",
    )

    d.scatter(
        uz[post],
        dz[post],
        s=16,
        color=POST_COLOR,
        alpha=0.76,
        label="2002–2022",
    )

    fit = stats.linregress(uz, dz)

    span = (
        max(
            np.nanmax(np.abs(uz)),
            np.nanmax(np.abs(dz)),
        )
        * 1.08
    )

    xx = np.linspace(-span, span, 200)

    d.plot(
        xx,
        fit.intercept + fit.slope * xx,
        color="#303030",
        lw=1.25,
    )

    d.set(
        xlim=(-span, span),
        ylim=(-span, span),
        xlabel="TP U500 (standardized)",
        ylabel="East dynamic (standardized)",
    )

    d.set_aspect(
        "equal",
        adjustable="box",
    )

    finish_axis(d)
    panel_label(d, "d")

    d.legend(
        loc="upper right",
        frameon=False,
        fontsize=6.2,
        labelspacing=0.2,
    )

    d.text(
        0.055,
        0.055,
        rf"$r_{{\mathrm{{raw}}}}={fit.rvalue:.3f}$",
        transform=d.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
        bbox={
            "facecolor": "white",
            "alpha": 0.78,
            "edgecolor": "none",
            "pad": 0.8,
        },
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save(fig, STEM)

    write_layout_qa(
        STEM,
        {
            "width_mm": WIDTH_MM,
            "height_mm": HEIGHT_MM,
            "map_style": "original-style Central outline",
            "central_region_longitude": list(CENTRAL_LON),
            "east_boundary": "thin connected line",
            "quiver_width": 0.0019,
            "panel_c": "raw and centered 9-year means",
            "panel_c_transition_annotation": False,
            "panel_d": "three-period scatter and overall raw correlation",
            "panel_alignment": {
                "c_left_aligned_with_a": True,
                "d_right_aligned_with_b": True,
            },
            "scatter_physical_ratio": (
                SCATTER_POS[2] * WIDTH_MM
                / (SCATTER_POS[3] * HEIGHT_MM)
            ),
            "raw_n": len(bridge),
        },
    )


if __name__ == "__main__":
    main()
