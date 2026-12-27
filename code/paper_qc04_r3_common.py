"""Shared Stage050 visual vocabulary for PaperQC-04 R3 figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from scipy import stats

from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = Path(os.environ.get("TPET_OUTPUT", ROOT / "build")).resolve()
FIG = OUT / "figures"
QA = OUT / "qa"
LOGS = OUT / "logs"
MM = 1 / 25.4
PRE = (1982, 1997)
POST = (2002, 2022)
PRE_COLOR = "#3B6FB6"
POST_COLOR = "#D95F0E"
BUFFER_COLOR = "#B8B0A3"
TEXT = "#252525"
CENTRAL = "#6A3D9A"

PRODUCTS = ["PML2.2", "GLASS-A", "ERA5-Land", "BESSv2", "GLEAM4.2a"]
PRODUCT_COLORS = {
    "PML2.2": "#1B9E77", "GLASS-A": "#D95F02", "ERA5-Land": "#7570B3",
    "BESSv2": "#E7298A", "GLEAM4.2a": "#66A61E",
}


def setup_style() -> None:
    for folder in (FIG, QA, LOGS):
        folder.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7.8, "axes.titlesize": 8.2, "axes.labelsize": 8.0,
        "xtick.labelsize": 7.0, "ytick.labelsize": 7.0, "legend.fontsize": 6.5,
        "axes.linewidth": 0.68, "xtick.major.width": 0.62, "ytick.major.width": 0.62,
        "xtick.major.size": 2.9, "ytick.major.size": 2.9,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 300, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def finish_axis(ax: plt.Axes, grid: bool = False) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_linewidth(0.68); spine.set_color("#303030")
    ax.tick_params(direction="in", top=True, right=True, pad=2.5)
    if grid:
        ax.grid(True, color="#D9D9D9", lw=0.42, alpha=0.62)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def panel_label(ax: plt.Axes, letter: str, *, inside: bool = True) -> None:
    ax.text(0.012 if inside else -0.11, 0.975 if inside else 1.02, f"({letter})",
            transform=ax.transAxes, ha="left", va="top" if inside else "bottom",
            fontsize=9.1, fontweight="bold", color=TEXT, zorder=50,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.74, "pad": 0.4})


def transition_band(ax: plt.Axes) -> None:
    ax.axvspan(1997.5, 2001.5, facecolor=BUFFER_COLOR, alpha=0.20,
               edgecolor="#8E877C", linewidth=0.45, zorder=0)


def segmented_line(ax: plt.Axes, years, values, color: str, *, lw=1.0, marker=True, alpha=1.0, zorder=4) -> None:
    years = np.asarray(years, dtype=int); values = np.asarray(values, dtype=float)
    style = dict(color=color, lw=lw, marker="o" if marker else None,
                 ms=1.65 if marker else 0, alpha=alpha, zorder=zorder)
    ax.plot(years[years <= 1997], values[years <= 1997], **style)
    ax.plot(years[years >= 2002], values[years >= 2002], **style)
    middle = (years >= 1997) & (years <= 2002)
    ax.plot(years[middle], values[middle], color=color, lw=lw * 0.9,
            marker="o" if marker else None, ms=1.5 if marker else 0,
            alpha=0.22, zorder=zorder - 1)


def fit_segment(ax: plt.Axes, years, values, period, color, *, lw=1.8, method="OLS", ls="-") -> float:
    years = np.asarray(years, dtype=float); values = np.asarray(values, dtype=float)
    take = (years >= period[0]) & (years <= period[1]) & np.isfinite(values)
    x, y = years[take], values[take]
    if method == "Theil-Sen":
        slope, intercept, _, _ = stats.theilslopes(y, x)
        yy = intercept + slope * x
    else:
        model = stats.linregress(x, y); slope = model.slope; yy = model.intercept + slope * x
    ax.plot(x, yy, color=color, lw=lw, ls=ls, zorder=10)
    return float(slope)


def map_axis(ax: plt.Axes, extent=(70, 110, 25, 45), *, show_y=True, ticks=(3, 3)) -> None:
    west, east, south, north = extent
    ax.set_xlim(west, east); ax.set_ylim(south, north)
    ax.set_aspect(1 / np.cos(np.deg2rad((south + north) / 2)), adjustable="box")
    xt = np.linspace(west, east, ticks[0]); yt = np.linspace(south, north, ticks[1])
    ax.set_xticks(xt); ax.set_yticks(yt)
    ax.set_xticklabels([f"{x:g}°E" for x in xt])
    ax.set_yticklabels([f"{y:g}°N" for y in yt] if show_y else [])
    finish_axis(ax)


def outlines(ax: plt.Axes, ds: xr.Dataset, *, central=True) -> None:
    if "tp_mask" in ds:
        ax.contour(ds.lon, ds.lat, ds.tp_mask, levels=[0.5], colors="#333333", linewidths=0.72, zorder=10)
    if central and "central_mask" in ds:
        ax.contour(ds.lon, ds.lat, ds.central_mask, levels=[0.5], colors=CENTRAL, linewidths=1.05, zorder=11)


def save(fig: plt.Figure, stem: str) -> list[Path]:
    outputs = [FIG / f"{stem}.{suffix}" for suffix in ("png", "pdf", "svg")]
    fig.savefig(outputs[0], dpi=300); fig.savefig(outputs[1]); fig.savefig(outputs[2]); plt.close(fig)
    return outputs


def write_layout_qa(stem: str, payload: dict) -> None:
    payload = {"record": "layout metadata", **payload}
    (QA / f"{stem}.layout-check.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
