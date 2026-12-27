#!/usr/bin/env python3
"""Figure 3 R3: restore Stage050 map hierarchy using W2 ET fields."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import xarray as xr

from paper_qc04_r3_common import *

STEM = "artF3_W2"
WIDTH_MM, HEIGHT_MM = 170, 121

# 统一几何参数：保证 a/c 上齐、b/c/cb 下齐、a/b/d 左齐、cb/d 右齐
Y_BOT = 0.495      # b、c、cb 统一下边缘
H_AB = 0.200       # a、b 各自高度
GAP_Y = 0.026      # a、b 之间的竖直间距（避免 25°N 与 45°N 贴在一起）
H_C = 2 * H_AB + GAP_Y  # 0.426，确保 top(a) == top(c) == top(cb) == 0.921

MAP_ASPECT = 1.639  # 保持与原图一致的物理宽高比
W_AB = round(H_AB * (HEIGHT_MM / WIDTH_MM) * MAP_ASPECT, 4)  # 0.2333
W_C = round(H_C * (HEIGHT_MM / WIDTH_MM) * MAP_ASPECT, 4)    # 0.4970

X_LEFT = 0.095     # a、b、d 统一左边缘（若觉得 d 左侧 y 标题偏紧可调至 0.100）
GAP_X = 0.055      # a/b 与 c 的水平间距
X_C = round(X_LEFT + W_AB + GAP_X, 4)   # 0.3833
GAP_CB = 0.014     # c 与 colorbar 的间距
W_CB = 0.014       # colorbar 宽度
X_CB = round(X_C + W_C + GAP_CB, 4)     # 0.8943
W_D = round((X_CB + W_CB) - X_LEFT, 4)  # 0.8133（d 右边缘对齐 cb 右边缘）

POSITIONS = {
    "a":  [X_LEFT, Y_BOT + H_AB + GAP_Y, W_AB, H_AB],
    "b":  [X_LEFT, Y_BOT,                W_AB, H_AB],
    "c":  [X_C,    Y_BOT,                W_C,  H_C],
    "cb": [X_CB,   Y_BOT,                W_CB, H_C],
    "d":  [X_LEFT, 0.090,                W_D,  0.315],
}


def draw_map(ax, ds, field, title, limit, letter, *, labels=True):
    mesh = ax.pcolormesh(
        ds.lon, ds.lat, ds[field].where(ds.tp_mask.astype(bool)),
        shading="auto", cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
        rasterized=True,
    )
    outlines(ax, ds)
    map_axis(ax, show_y=True, ticks=(5, 5))
    if not labels:
        ax.tick_params(labelbottom=False)
    panel_label(ax, letter)
    ax.text(
        0.15 if letter != "c" else 0.10, 0.965, title,
        transform=ax.transAxes, va="top", fontsize=8.4,
        bbox={"facecolor": "white", "alpha": 0.68, "edgecolor": "none", "pad": 0.5},
    )
    return mesh


def main() -> None:
    setup_style()
    with xr.open_dataset(DATA / "04_F3_ET_W2_maps.nc") as source:
        ds = source.load()
    series = pd.read_csv(DATA / "04_F3_regional_ET_series.csv")
    fields = ["core5_median_pre_slope", "core5_median_post_slope", "core5_median_delta_slope"]
    finite = np.concatenate([
        ds[name].where(ds.tp_mask.astype(bool)).values[
            np.isfinite(ds[name].where(ds.tp_mask.astype(bool)).values)
        ]
        for name in fields
    ])
    limit = max(1.5, float(np.nanpercentile(np.abs(finite), 97)))

    fig = plt.figure(figsize=(WIDTH_MM * MM, HEIGHT_MM * MM))
    axes = {key: fig.add_axes(pos) for key, pos in POSITIONS.items()}

    mesh = draw_map(axes["a"], ds, fields[0], "Pre slope", limit, "a", labels=False)
    draw_map(axes["b"], ds, fields[1], "Post slope", limit, "b")
    draw_map(axes["c"], ds, fields[2], "Δslope: post − pre", limit, "c")

    # 锁定实际渲染框并二次精确对齐 cb 与 d（防止 map_axis 内部 aspect 引起细微偏移）
    for key in ("a", "b", "c"):
        axes[key].set_anchor("W")
        axes[key].apply_aspect()
    pos_b = axes["b"].get_position()
    pos_c = axes["c"].get_position()
    axes["cb"].set_position([pos_c.x1 + GAP_CB, pos_c.y0, W_CB, pos_c.height])
    pos_cb = axes["cb"].get_position()
    # 默认 d 右沿对齐 cb 右沿；若想对齐 c 右沿，把下面的 pos_cb.x1 改为 pos_c.x1
    axes["d"].set_position([pos_b.x0, POSITIONS["d"][1], pos_cb.x1 - pos_b.x0, POSITIONS["d"][3]])

    cb = fig.colorbar(mesh, cax=axes["cb"], orientation="vertical")
    cb.set_label("ET slope / Δslope (mm yr⁻¹)", fontsize=8, labelpad=5)  # 改为单行
    cb.set_ticks([-2, -1, 0, 1, 2])
    cb.ax.tick_params(direction="in", labelsize=7.3, length=2.8)

    ax = axes["d"]
    regional = series[series.region.eq("Central")]
    transition_band(ax)
    for product in PRODUCTS:
        row = regional[
            (regional.series_type.eq("product")) & (regional.product_or_center.eq(product))
        ].sort_values("year")
        segmented_line(ax, row.year, row.anomaly, PRODUCT_COLORS[product], lw=0.75, alpha=0.46, marker=False)
    center = regional[regional.series_type.eq("core5_summary")].sort_values("year")
    ax.fill_between(center.year, center.q25, center.q75, color=CENTRAL, alpha=0.12, lw=0)
    segmented_line(ax, center.year, center.anomaly, CENTRAL, lw=1.45)
    pre = fit_segment(ax, center.year, center.anomaly, PRE, PRE_COLOR, lw=1.9)
    post = fit_segment(ax, center.year, center.anomaly, POST, POST_COLOR, lw=1.9)
    ax.axhline(0, color="#777777", lw=0.5)
    ax.set(
        xlim=(1981.5, 2022.5),
        xticks=(1982, 1990, 1997, 2002, 2010, 2022),
        xlabel="Year",
        ylabel="Central ET anomaly (mm)",
    )
    finish_axis(ax)
    panel_label(ax, "d")

    handles = [Line2D([0], [0], color=PRODUCT_COLORS[p], lw=1.5, label=p) for p in PRODUCTS]
    ax.legend(
        handles=handles, ncol=5, loc="upper left", bbox_to_anchor=(0.072, 0.995),
        frameon=False, columnspacing=0.9, handlelength=1.55, borderaxespad=0,
    )

    # 合并为一个文本框，避免两行重叠；若只保留 Δslope 一行，删除第一行字符串即可
    annot = (
        rf"pre {pre:+.2f} mm yr⁻¹ $\rightarrow$ post {post:+.2f} mm yr⁻¹"
        "\n"
        f"Δslope {post - pre:+.2f} mm yr⁻¹"
    )
    ax.text(
        0.99, 0.05, annot, transform=ax.transAxes,
        ha="right", va="bottom", fontsize=7.0, linespacing=1.3,
        bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.5},
    )

    save(fig, STEM)
    write_layout_qa(
        STEM,
        {
            "width_mm": WIDTH_MM,
            "height_mm": HEIGHT_MM,
            "c_to_a_area_ratio": POSITIONS["c"][2] * POSITIONS["c"][3] / (POSITIONS["a"][2] * POSITIONS["a"][3]),
            "d_to_a_area_ratio": POSITIONS["d"][2] * POSITIONS["d"][3] / (POSITIONS["a"][2] * POSITIONS["a"][3]),
        },
    )


if __name__ == "__main__":
    main()