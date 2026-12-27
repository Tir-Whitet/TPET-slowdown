
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Figure 2 R3: buffered transition period and confirmed trend estimates.

Revision:
1. Retain the 1998-2002 transition band.
2. Increase x-axis tick density.
3. Increase font sizes modestly.
4. Align climate-panel titles to the upper right.
5. Move all legends slightly downward.
6. Add pre/post trend annotations to all panels.
7. Remove the bottom "Year" label.
8. Remove the "W2" prefix from the ET trend annotation.
9. Reduce excessive vertical spacing.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from paper_qc04_r3_common import *


STEM = "artF2_W2_v2"

WIDTH_MM, HEIGHT_MM = 170, 112

# Five-year ticks, including the transition-band boundaries.
XTICKS = (
    1982, 1987, 1992, 1997, 2002,
    2007, 2012, 2017, 2022,
)

# Slightly tighter layout than the previous version.
GRID_LEFT = 0.085
GRID_RIGHT = 0.985
GRID_BOTTOM = 0.085
GRID_TOP = 0.945

HEIGHT_RATIOS = [0.88, 1.20]
HSPACE = 0.24
WSPACE = 0.25

# Font sizes in points.
TITLE_SIZE = 8.5
LABEL_SIZE = 8.5
TICK_SIZE = 7.0
LEGEND_SIZE = 6.8
ANNOTATION_SIZE = 6.2


def linear_slope(years, values, window):
    """Calculate a linear slope over an inclusive year window."""

    start, end = window

    data = pd.DataFrame({
        "year": np.asarray(years),
        "value": np.asarray(values),
    })

    data = data.loc[
        data["year"].between(start, end)
    ].dropna()

    if len(data) < 2:
        return np.nan

    return float(
        np.polyfit(
            data["year"].to_numpy(dtype=float),
            data["value"].to_numpy(dtype=float),
            1,
        )[0]
    )

def add_full_period_trend(ax, years, values):
    """Add a dashed linear trend across the full study period."""

    x = pd.to_numeric(
        pd.Series(years), errors="coerce"
    ).to_numpy(dtype=float)

    y = pd.to_numeric(
        pd.Series(values), errors="coerce"
    ).to_numpy(dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    if valid.sum() < 2:
        return

    coef = np.polyfit(x[valid], y[valid], 1)
    xfit = np.linspace(x[valid].min(), x[valid].max(), 200)

    ax.plot(
        xfit,
        np.polyval(coef, xfit),
        color="#777777",
        linestyle=(0, (3, 2)),
        linewidth=1.0,
        alpha=0.9,
        zorder=1.8,
    )

def add_trend_annotation(
    ax,
    pre,
    post,
    unit,
    prefix="MJJAS",
    decimals=3,
):
    """Add pre/post trend estimates at the lower-right corner."""

    delta = post - pre

    text = (
        f"{prefix} pre {pre:+.{decimals}f} → "
        f"post {post:+.{decimals}f}\n"
        f"Δ {delta:+.{decimals}f} {unit}"
    )

    ax.text(
        0.985,
        0.045,
        text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=ANNOTATION_SIZE,
        linespacing=1.15,
        bbox={
            "facecolor": "white",
            "alpha": 0.80,
            "edgecolor": "none",
            "pad": 1.2,
        },
        zorder=20,
    )


def style_axis(ax):
    """Apply consistent typography and subtle grid lines."""

    finish_axis(ax)

    ax.set_axisbelow(True)

    ax.grid(
        True,
        axis="both",
        color="#D9D9D9",
        linewidth=0.35,
        alpha=0.65,
    )

    ax.tick_params(
        axis="both",
        labelsize=TICK_SIZE,
        pad=2.0,
        length=2.0,
        width=0.6,
    )

def main() -> None:

    setup_style()

    climate = pd.read_csv(
        DATA / "04_F2_climate_series.csv"
    )

    et = pd.read_csv(
        DATA / "04_F2_ET_series.csv"
    )

    fig = plt.figure(
        figsize=(
            WIDTH_MM * MM,
            HEIGHT_MM * MM,
        )
    )

    grid = fig.add_gridspec(
        2,
        2,
        left=GRID_LEFT,
        right=GRID_RIGHT,
        bottom=GRID_BOTTOM,
        top=GRID_TOP,
        height_ratios=HEIGHT_RATIOS,
        hspace=HSPACE,
        wspace=WSPACE,
    )

    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, :]),
    ]

    # ========================================================
    # Panels a-b: climate context
    # ========================================================

    climate_defs = (
        ("T", "Near-surface air temperature", "#C44E52"),
        ("P", "Precipitation", "#2C7FB8"),
    )

    for i, (variable, title, color) in enumerate(climate_defs):

        ax = axes[i]

        annual = climate.loc[
            climate["variable"].eq(variable)
            & climate["aggregation"].eq("annual")
        ].sort_values("year")

        warm = climate.loc[
            climate["variable"].eq(variable)
            & climate["aggregation"].eq("May-September")
        ].sort_values("year")

        # Preserve the transition-period shading.
        transition_band(ax)

        add_full_period_trend(
            ax,
            warm["year"],
            warm["standardized_anomaly"],
        )
        # Annual series: grey background context.
        segmented_line(
            ax,
            annual["year"],
            annual["standardized_anomaly"],
            "#A7A7A7",
            lw=0.72,
            alpha=0.65,
        )

        # MJJAS series: colored foreground.
        segmented_line(
            ax,
            warm["year"],
            warm["standardized_anomaly"],
            color,
            lw=1.05,
            alpha=0.90,
        )

        # Segmented fits on the displayed standardized anomalies.
        pre_fit = fit_segment(
            ax,
            warm["year"],
            warm["standardized_anomaly"],
            PRE,
            PRE_COLOR,
            lw=1.75,
        )

        post_fit = fit_segment(
            ax,
            warm["year"],
            warm["standardized_anomaly"],
            POST,
            POST_COLOR,
            lw=1.75,
        )

        ax.axhline(
            0,
            color="#777777",
            lw=0.5,
            zorder=1,
        )

        ax.set(
            xlim=(1981.5, 2022.5),
            xticks=XTICKS,
            ylabel="Standardized anomaly",
            xlabel="",
        )

        ax.set_ylabel(
            "Standardized anomaly",
            fontsize=LABEL_SIZE,
        )

        # Match Figure 2: title aligned right above the axes.
        ax.set_title(
            title,
            loc="right",
            pad=4,
            fontsize=TITLE_SIZE,
        )

        style_axis(ax)

        panel_label(
            ax,
            chr(97 + i),
        )

        # Move the legend down slightly.
        handles = [
            Line2D(
                [0], [0],
                color="#A7A7A7",
                lw=1.0,
                marker="o",
                markersize=2.5,
                label="Annual",
            ),
            Line2D(
                [0], [0],
                color=color,
                lw=1.3,
                marker="o",
                markersize=2.5,
                label="MJJAS",
            ),
            # Line2D(
            #     [0], [0],
            #     color="#777777",
            #     lw=1.0,
            #     linestyle="--",
            #     label="Full-period trend",
            # ),
        ]

        ax.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.075, 0.88),
            ncol=3,
            frameon=False,
            fontsize=LEGEND_SIZE,
            handlelength=1.2,
            handletextpad=0.3,
            columnspacing=0.6,
            borderaxespad=0,
        )

        # Prefer physical-unit trends if the CSV contains the
        # original anomaly column; otherwise report trends in
        # standardized-anomaly units.
        if "anomaly" in warm.columns:

            pre_annotation = linear_slope(
                warm["year"],
                warm["anomaly"],
                PRE,
            )

            post_annotation = linear_slope(
                warm["year"],
                warm["anomaly"],
                POST,
            )

            slope_unit = (
                "°C yr⁻¹"
                if variable == "T"
                else "mm yr⁻¹"
            )

        else:

            pre_annotation = pre_fit
            post_annotation = post_fit
            slope_unit = "standardized units yr⁻¹"

        if (
            np.isfinite(pre_annotation)
            and np.isfinite(post_annotation)
        ):
            add_trend_annotation(
                ax,
                pre_annotation,
                post_annotation,
                slope_unit,
                prefix="MJJAS",
                decimals=3,
            )

    # ========================================================
    # Panel c: ET multi-product ensemble
    # ========================================================

    ax = axes[2]

    transition_band(ax)

    center = et.loc[
        et["series_type"].eq("core5_summary")
    ].sort_values("year")

    add_full_period_trend(
        ax,
        center["year"],
        center["anomaly"],
    )

    product_rows = et.loc[
        et["series_type"].eq("product")
    ]

    for product in PRODUCTS:

        row = product_rows.loc[
            product_rows["product"].eq(product)
        ].sort_values("year")

        segmented_line(
            ax,
            row["year"],
            row["anomaly"],
            PRODUCT_COLORS[product],
            lw=0.75,
            alpha=0.48,
            marker=False,
        )

    center = et.loc[
        et["series_type"].eq("core5_summary")
    ].sort_values("year")

    # Retain the interquartile range and annual median.
    ax.fill_between(
        center["year"],
        center["q25"],
        center["q75"],
        color="#2E2E2E",
        alpha=0.12,
        lw=0,
    )

    segmented_line(
        ax,
        center["year"],
        center["anomaly"],
        "#202020",
        lw=1.35,
    )

    pre = fit_segment(
        ax,
        center["year"],
        center["anomaly"],
        PRE,
        PRE_COLOR,
        lw=1.9,
    )

    post = fit_segment(
        ax,
        center["year"],
        center["anomaly"],
        POST,
        POST_COLOR,
        lw=1.9,
    )

    ax.axhline(
        0,
        color="#777777",
        lw=0.5,
        zorder=1,
    )

    ax.set(
        xlim=(1981.5, 2022.5),
        xticks=XTICKS,
        xlabel="",
        ylabel="ET product-own anomaly (mm)",
    )

    ax.set_ylabel(
        "ET product-own anomaly (mm)",
        fontsize=LABEL_SIZE,
    )

    # No redundant "Year" label.
    style_axis(ax)

    panel_label(
        ax,
        "c",
    )

    handles = [
        Line2D(
            [0], [0],
            color=PRODUCT_COLORS[p],
            lw=1.4,
            label=p,
        )
        for p in PRODUCTS
    ]

    handles.append(
        Line2D(
            [0], [0],
            color="#202020",
            lw=1.6,
            label="Annual median",
        )
    )
    # handles.append(
    #     Line2D(
    #         [0], [0],
    #         color="#777777",
    #         lw=1.0,
    #         linestyle="--",
    #         label="Full-period trend",
    #     )
    # )

    # Slightly lower than the original top-aligned legend.
    ax.legend(
        handles=handles,
        ncol=6,
        loc="upper left",
        bbox_to_anchor=(0.035, 0.965),
        frameon=False,
        fontsize=LEGEND_SIZE,
        columnspacing=0.72,
        handlelength=1.45,
        handletextpad=0.35,
        borderaxespad=0,
    )

    # Retain the trend information but remove the "W2" prefix.
    ax.text(
        0.99,
        0.065,
        (
            f"pre {pre:+.2f} → post {post:+.2f}\n"
            f"Δslope {post - pre:+.2f} mm yr⁻¹"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=ANNOTATION_SIZE,
        linespacing=1.15,
        bbox={
            "facecolor": "white",
            "alpha": 0.80,
            "edgecolor": "none",
            "pad": 1.2,
        },
        zorder=20,
    )

    # ========================================================
    # Export
    # ========================================================

    save(fig, STEM)

    write_layout_qa(
        STEM,
        {
            "width_mm": WIDTH_MM,
            "height_mm": HEIGHT_MM,
            "panels": ["a", "b", "c"],
            "transition_band": [1997.5, 2001.5],
            "x_ticks": list(XTICKS),
            "bottom_year_label": "removed",
            "climate_trend_annotations": True,
            "et_trend_annotation": "pre/post and delta; no W2 prefix",
            "legend_position": "lowered",
            "grid_hspace": HSPACE,
        },
    )

    plt.close(fig)


if __name__ == "__main__":
    main()
