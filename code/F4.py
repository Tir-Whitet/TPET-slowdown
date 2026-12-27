
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Figure 4 R3 alternative: five variables with TPMFD downward SWD."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

import pandas as pd
import xarray as xr

from paper_qc04_r3_common import *


STEM = "artF4_five_variables_SWD"

WIDTH_MM, HEIGHT_MM = 170, 85

VARIABLES = ("P", "SM", "VPD", "SWD", "Wind")
LEFTS = (0.055, 0.245, 0.435, 0.625, 0.815)
PANEL_WIDTH = 0.145

TIME_BOTTOM, TIME_HEIGHT = 0.645, 0.205
MAP_BOTTOM, MAP_HEIGHT = 0.325, 0.210
CB_BOTTOM, CB_HEIGHT = 0.270, 0.010


DEFS = {
    "P": (
        "Precipitation",
        "P_equal_weight_delta_slope",
        "mm yr⁻¹",
        "#2C7FB8",
        16.0,
    ),
    "SM": (
        "SM",
        "SM_equal_weight_delta_slope",
        "m³ m⁻³ yr⁻¹",
        "#41AB5D",
        0.005,
    ),
    "VPD": (
        "VPD",
        "VPD_TPMFD_delta_slope",
        "kPa yr⁻¹",
        "#D95F0E",
        0.014,
    ),
    "SWD": (
        "SWD",
        "SWD_TPMFD_delta_slope",
        "W m⁻² yr⁻¹",
        "#756BB1",
        2.0,
    ),
    "Wind": (
        "Wind",
        "Wind_TPMFD_delta_slope",
        "m s⁻¹ yr⁻¹",
        "#238B8E",
        0.090,
    ),
}


SOURCE_COLORS = {
    "P": {
        "TPMFD": "#80B1D3",
        "CHIRPS": "#1F78B4",
    },
    "SM": {
        "ERA5-Land swvl1": "#7FC97F",
        "SiTHv2 SM1": "#1B7837",
    },
    "SWD": {
        "TPMFD downward shortwave radiation": "#B3A2D8",
    },
}


UNITS = {
    "P": "mm",
    "SM": "m³ m⁻³",
    "VPD": "kPa",
    "SWD": "W m⁻²",
    "Wind": "m s⁻¹",
}


def product_label(product: str) -> str:
    return {
        "ERA5-Land swvl1": "ERA5-Land",
        "SiTHv2 SM1": "SiTHv2",
        "TPMFD downward shortwave radiation": "TPMFD",
    }.get(product, product)


def add_legend(ax, handles, var):
    """Panel-specific legend placement."""

    # Panel a: no legend.
    if var == "P":
        return

    if len(handles) > 1:
        legend_handles = list(handles)
        legend_handles.append(
            Line2D(
                [0], [0],
                color=DEFS[var][3],
                lw=1.5,
                label="Mean",
            )
        )

        if var == "SM":
            # Panel b: lower-right corner.
            ax.legend(
                handles=legend_handles,
                loc="lower right",
                bbox_to_anchor=(0.99, 0.025),
                frameon=False,
                fontsize=4.8,
                handlelength=1.15,
                handletextpad=0.25,
                labelspacing=0.15,
                borderaxespad=0,
            )
        else:
            ax.legend(
                handles=legend_handles,
                loc="upper left",
                bbox_to_anchor=(0.0, 0.86),
                frameon=False,
                fontsize=4.8,
                handlelength=1.15,
                handletextpad=0.25,
                labelspacing=0.15,
                borderaxespad=0,
            )


def main() -> None:

    setup_style()

    series = pd.read_csv(
        DATA / "04_F4_SWD_Central_series.csv"
    )

    with xr.open_dataset(
        DATA / "04_F4_SWD_W2_maps.nc"
    ) as source:
        maps = source.load()

    fig = plt.figure(
        figsize=(WIDTH_MM * MM, HEIGHT_MM * MM)
    )

    tops = [
        fig.add_axes([
            x, TIME_BOTTOM, PANEL_WIDTH, TIME_HEIGHT
        ])
        for x in LEFTS
    ]

    map_axes = [
        fig.add_axes([
            x, MAP_BOTTOM, PANEL_WIDTH, MAP_HEIGHT
        ])
        for x in LEFTS
    ]

    cbs = [
        fig.add_axes([
            x, CB_BOTTOM, PANEL_WIDTH, CB_HEIGHT
        ])
        for x in LEFTS
    ]

    for i, var in enumerate(VARIABLES):

        title, map_name, unit, color, limit = DEFS[var]
        ax = tops[i]

        subset = series.loc[
            series["variable"].eq(var)
        ].copy()

        # ----------------------------------------------------
        # A. Time series
        # ----------------------------------------------------

        transition_band(ax)

        handles = []

        product_rows = subset.loc[
            subset["series_type"].eq("product")
        ].copy()

        # Panel a: TPMFD only; remove CHIRPS.
        if var == "P":
            product_rows = product_rows.loc[
                product_rows["product"].eq("TPMFD")
            ].copy()

        for product, group in product_rows.groupby("product"):

            group = group.sort_values("year")

            product_color = SOURCE_COLORS.get(
                var, {}
            ).get(product, "#8C8C8C")

            if var == "P":

                # Thicker TPMFD line.
                segmented_line(
                    ax,
                    group["year"],
                    group["anomaly"],
                    product_color,
                    lw=1.35,
                    alpha=0.95,
                    # marker=False,
                    marker=True,
                    zorder=3,
                )

                # Black circular markers, matching the visual
                # weight of the other time-series panels.
                # ax.plot(
                #     group["year"],
                #     group["anomaly"],
                #     linestyle="None",
                #     marker="o",
                #     markersize=1.8,
                #     markerfacecolor="#8C8C8C",
                #     markeredgecolor="#8C8C8C",
                #     markeredgewidth=0,
                #     zorder=6,
                # )

            else:

                segmented_line(
                    ax,
                    group["year"],
                    group["anomaly"],
                    product_color,
                    lw=0.65,
                    alpha=0.72,
                    marker=False,
                    zorder=2,
                )

            handles.append(
                Line2D(
                    [0], [0],
                    color=product_color,
                    lw=1.1,
                    label=product_label(product),
                )
            )

        center = subset.loc[
            subset["series_type"].eq("center")
        ].sort_values("year")

        if len(center) != 41:
            raise AssertionError(
                f"{var} center series must contain 41 years; "
                f"found {len(center)}"
            )

        if var == "P":

            # Fit the displayed TPMFD series, not the hidden Mean.
            fit_data = product_rows.sort_values("year")

            if len(fit_data) != 41:
                raise AssertionError(
                    "TPMFD series must contain 41 years; "
                    f"found {len(fit_data)}"
                )

        else:

            # Preserve the original Mean curve for panels b-e.
            segmented_line(
                ax,
                center["year"],
                center["anomaly"],
                color,
                lw=1.12,
                marker=True,
                zorder=5,
            )

            fit_data = center

        # Segmented growth trends.
        fit_segment(
            ax,
            fit_data["year"],
            fit_data["anomaly"],
            PRE,
            "#3A3A3A",
            lw=1.45,
        )

        fit_segment(
            ax,
            fit_data["year"],
            fit_data["anomaly"],
            POST,
            "#3A3A3A",
            lw=1.45,
        )

        ax.axhline(
            0,
            color="#777777",
            lw=0.48,
        )

        ax.set(
            xlim=(1981.5, 2022.5),
            xticks=(1982, 2000, 2022),
            xlabel="",
            ylabel="",
        )

        ax.set_title(
            f"{title} ({UNITS[var]})",
            pad=4.5,
            fontsize=7.5,
        )

        finish_axis(ax)

        panel_label(
            ax,
            chr(97 + i),
            inside=True,
        )

        ax.tick_params(
            axis="y",
            pad=1.2,
            labelsize=6.2,
        )

        add_legend(ax, handles, var)

        # ----------------------------------------------------
        # B. Spatial Δslope maps
        # ----------------------------------------------------

        field = maps[map_name].where(
            maps.tp_mask.astype(bool)
        )

        mesh = map_axes[i].pcolormesh(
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

        outlines(map_axes[i], maps)

        map_axis(
            map_axes[i],
            show_y=True,
            ticks=(3, 3),
        )

        map_axes[i].tick_params(
            axis="x",
            labelsize=5.3,
            pad=2.0,
        )

        map_axes[i].tick_params(
            axis="y",
            labelsize=5.3,
            pad=4.0,
        )

        # Shared latitude labels: panel f only.
        if i > 0:
            map_axes[i].tick_params(
                axis="y",
                labelleft=False,
            )

        map_axes[i].set_title(
            f"{var} Δslope",
            pad=4.5,
            fontsize=7.5,
        )

        panel_label(
            map_axes[i],
            chr(102 + i),
            inside=True,
        )

        # ----------------------------------------------------
        # C. Colorbars
        # ----------------------------------------------------

        colorbar = fig.colorbar(
            mesh,
            cax=cbs[i],
            orientation="horizontal",
            ticks=(-limit, 0, limit),
        )

        colorbar.set_label(
            unit,
            fontsize=5.8,
            labelpad=0.4,
        )

        colorbar.ax.tick_params(
            labelsize=5.3,
            pad=0.8,
            length=2.2,
            direction="in",
        )

        colorbar.outline.set_linewidth(0.5)

    save(fig, STEM)

    write_layout_qa(
        STEM,
        {
            "width_mm": WIDTH_MM,
            "height_mm": HEIGHT_MM,
            "columns": 5,
            "variables": list(VARIABLES),
            "fourth_variable": (
                "TPMFD downward shortwave radiation (SWD)"
            ),
            "external_colorbars": 5,
            "top_axis_height_fraction": TIME_HEIGHT,
            "map_axis_height_fraction": MAP_HEIGHT,
            "colorbar_height_fraction": CB_HEIGHT,
            "precipitation_timeseries": "TPMFD only",
            "precipitation_markers": "black circles",
            "precipitation_fit": "TPMFD segmented trends",
            "panel_a_legend": "removed",
            "panel_b_legend": "lower right",
            "time_axis_ticks": [1982, 2000, 2022],
            "latitude_labels": "first map panel only",
        },
    )


if __name__ == "__main__":
    main()
