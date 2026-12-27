# -*- coding: utf-8 -*-

"""
Figure 5 R3: Stage050 Central MFC, W2 buffered version.

Revision:
1. Retain W2 transition band (1998-2002).
2. Retain W2 time series, spatial map and Theil-Sen trends.
3. Adopt cleaner x-axis ticks from the no-buffer layout.
4. Remove the x-axis label "Year".
5. Preserve the original map extent and automatic color scale.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

import numpy as np
import pandas as pd
import xarray as xr

from paper_qc04_r3_common import *


# ============================================================
# Figure configuration
# ============================================================

STEM = "artF5_W2"

WIDTH_MM, HEIGHT_MM = 170, 58

EXTENT = (72, 107, 26, 42)

LEFT_X = 0.070
RIGHT_X = 0.520
PANEL_WIDTH = 0.400

CB_X = 0.928
CB_WIDTH = 0.010
BOTTOM = 0.220

# Geographic aspect correction.
ASPECT = 1 / math.cos(
    math.radians((EXTENT[2] + EXTENT[3]) / 2)
)

HEIGHT = (
    PANEL_WIDTH
    * WIDTH_MM / HEIGHT_MM
    * (EXTENT[3] - EXTENT[2])
    / (EXTENT[1] - EXTENT[0])
    * ASPECT
)

# Adopt the cleaner decade ticks from the no-buffer figure.
XTICKS = (1990, 2000, 2010, 2020)


# ============================================================
# Main
# ============================================================

def main() -> None:

    setup_style()

    # --------------------------------------------------------
    # A. Read W2 time series
    # --------------------------------------------------------

    series = pd.read_csv(
        DATA / "04_F5_MFC_series.csv"
    )

    central = series.loc[
        series["region"].eq("Central")
    ].sort_values("year")

    if len(central) != 41:
        raise AssertionError(
            f"Central MFC series should contain 41 years; "
            f"found {len(central)}"
        )

    # --------------------------------------------------------
    # B. Read W2 spatial map
    # --------------------------------------------------------

    with xr.open_dataset(
        DATA / "04_F5_MFC_W2_map.nc"
    ) as source:
        maps = source.load()

    # --------------------------------------------------------
    # C. Read W2 Theil-Sen trend estimates
    # --------------------------------------------------------

    trends = pd.read_csv(
        DATA / "04_F5_MFC_trends.csv"
    )

    trend_rows = trends.loc[
        trends["scheme"].eq("W2")
        & trends["estimator"].eq("Theil-Sen")
    ]

    if len(trend_rows) != 1:
        raise AssertionError(
            "Expected exactly one W2 Theil-Sen trend record; "
            f"found {len(trend_rows)}"
        )

    trend = trend_rows.iloc[0]

    pre = float(trend["pre_slope"]) * 1e6
    post = float(trend["post_slope"]) * 1e6
    delta = post - pre

    # --------------------------------------------------------
    # D. Figure and axes
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(
            WIDTH_MM * MM,
            HEIGHT_MM * MM,
        )
    )

    ax = fig.add_axes([
        LEFT_X,
        BOTTOM,
        PANEL_WIDTH,
        HEIGHT,
    ])

    am = fig.add_axes([
        RIGHT_X,
        BOTTOM,
        PANEL_WIDTH,
        HEIGHT,
    ])

    ac = fig.add_axes([
        CB_X,
        BOTTOM,
        CB_WIDTH,
        HEIGHT,
    ])

    # --------------------------------------------------------
    # E. Panel a: Central MFC time series
    # --------------------------------------------------------

    years = central["year"].to_numpy()

    values = (
        central["MFC_kg_m-2_s-1"].to_numpy()
        * 1e6
    )

    # Retain W2 transition shading.
    transition_band(ax)

    segmented_line(
        ax,
        years,
        values,
        "#5E3C99",
        lw=1.15,
    )

    # Preserve the original W2 segmented Theil-Sen fits.
    fit_segment(
        ax,
        years,
        values,
        PRE,
        PRE_COLOR,
        lw=1.9,
        method="Theil-Sen",
    )

    fit_segment(
        ax,
        years,
        values,
        POST,
        POST_COLOR,
        lw=1.9,
        method="Theil-Sen",
    )

    ax.set(
        xlim=(1981.5, 2022.5),
        xticks=XTICKS,
        xlabel="",
        ylabel="MFC (10⁻⁶ kg m⁻² s⁻¹)",
    )

    finish_axis(
        ax,
        grid=True,
    )

    ax.tick_params(
        axis="both",
        length=2.5,
    )

    panel_label(
        ax,
        "a",
    )

    # W2 trend annotation.
    ax.text(
        0.43,
        0.91,
        (
            f"growth slope {pre:+.2f} → {post:+.2f}\n"
            f"Δslope {delta:+.2f}"
        ),
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.3,
        color="#303030",
        bbox={
            "facecolor": "white",
            "edgecolor": "#BEBEBE",
            "boxstyle": "round,pad=0.22",
            "alpha": 0.82,
        },
    )

    # --------------------------------------------------------
    # F. Panel b: W2 spatial Δslope map
    # --------------------------------------------------------

    field = (
        maps["MFC_W2_delta_slope"]
        .where(maps["tp_mask"].astype(bool))
        * 1e7
    )

    # Keep the original W2 data-driven color scale.
    limit = max(
        2.0,
        float(
            np.nanpercentile(
                np.abs(field),
                98,
            )
        ),
    )

    mesh = am.pcolormesh(
        maps.lon,
        maps.lat,
        field,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(
            vmin=-limit,
            vcenter=0,
            vmax=limit,
        ),
        shading="auto",
        rasterized=True,
    )

    outlines(
        am,
        maps,
    )

    map_axis(
        am,
        EXTENT,
        show_y=True,
        ticks=(4, 5),
    )

    am.set_xticks(
        (75, 85, 95, 105)
    )

    am.set_xticklabels(
        ("75°E", "85°E", "95°E", "105°E")
    )

    am.set_yticks(
        (26, 30, 34, 38, 42)
    )

    am.set_yticklabels(
        ("26°N", "30°N", "34°N", "38°N", "42°N")
    )

    am.tick_params(
        axis="both",
        length=2.5,
    )

    panel_label(
        am,
        "b",
    )

    # --------------------------------------------------------
    # G. Colorbar
    # --------------------------------------------------------

    cb = fig.colorbar(
        mesh,
        cax=ac,
        orientation="vertical",
    )

    cb.set_label(
        "10⁻⁷ kg m⁻² s⁻¹ yr⁻¹",
        fontsize=8,
        labelpad=2.5,
    )

    cb.ax.tick_params(
        direction="in",
        labelsize=7.5,
        length=2.7,
    )

    # --------------------------------------------------------
    # H. Export
    # --------------------------------------------------------

    save(
        fig,
        STEM,
    )

    write_layout_qa(
        STEM,
        {
            "width_mm": WIDTH_MM,
            "height_mm": HEIGHT_MM,
            "panel_height_fraction": HEIGHT,
            "colorbar_aligned": True,
            "colorbar_width_fraction": CB_WIDTH,
            "statistical_scheme": "W2",
            "estimator": "Theil-Sen",
            "transition_band": [1997.5, 2001.5],
            "time_axis_ticks": list(XTICKS),
            "time_axis_label": "removed",
            "map_source": "04_F5_MFC_W2_map.nc",
            "trend_source": "W2 Theil-Sen",
        },
    )

    plt.close(fig)


if __name__ == "__main__":
    main()
