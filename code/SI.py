"""Sensitivity analysis and SI exports. Use --check to verify all archive comparisons."""
import logging,sys
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = Path(os.environ.get("TPET_OUTPUT", ROOT / "build")).resolve()
FIG = OUT / "figures"
QA = OUT / "qa"
LOGS = OUT / "logs"
EXP = ROOT
R3 = S09 = QC = DATA / "checks"
STEM = FIG / "FigS_ET_window_sensitivity"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox, blended_transform_factory
import numpy as np
import pandas as pd
from scipy.stats import linregress

YEARS = np.arange(1982, 2023)
PRODUCTS = ["PML2.2", "GLASS-A", "ERA5-Land", "BESSv2", "GLEAM4.2a"]
ENSEMBLE = "Five-product annual median"
REGIONS = ["Entire TP", "Central TP"]
SERIES = {
    "Entire TP": ("04_F2_ET_series.csv", "geometry", "TP", "product"),
    "Central TP": ("04_F3_regional_ET_series.csv", "region", "Central", "product_or_center"),
}
BUFFERS = [
    ("B0", 1999, 2000),
    ("B2", 1998, 2001),
    ("W2/B4", 1997, 2002),
    ("B6", 1996, 2003),
    ("B8/W3", 1995, 2004),
]
SPLITS = [(f"Split {year}", year - 1, year) for year in range(1995, 2006)]
SLOPES = ["pre_slope", "post_slope", "delta_slope"]
TOL = 1e-9
WIDTH_MM, HEIGHT_MM, DPI = 170, 91, 600
MARKERS = ["o", "s", "^", "v", "D", "*"]
COLORS = ["#15806E", "#B65411", "#5D57A2", "#A83569", "#597D26", "#202020"]
SUMMARY = DATA / "window_summary.csv"
PLOT_DATA = DATA / "figure_source_data.csv"
TABLE_S1_CSV = OUT / "table_s1_dividing_years.csv"
TABLE_S1_MD = OUT / "Table_S1_ET_dividing_years.md"


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def get_series(region):
    name, field, code, member = SERIES[region]
    df = read(DATA / name)
    df = df[df[field].eq(code)]
    products = df[df.series_type.eq("product") & df[member].isin(PRODUCTS)]
    raw = products.pivot(index="year", columns=member, values="ET_MJJAS_mm").loc[:, PRODUCTS]
    anomalies = products.pivot(index="year", columns=member, values="anomaly").loc[:, PRODUCTS]
    center = df[df.series_type.eq("core5_summary")].sort_values("year")
    np.testing.assert_array_equal(raw.index, YEARS)
    np.testing.assert_array_equal(center.year, YEARS)
    assert np.isfinite(raw.to_numpy()).all()
    np.testing.assert_allclose(raw - raw.mean(), anomalies, rtol=0, atol=TOL)
    np.testing.assert_allclose(anomalies.median(axis=1), center.anomaly, rtol=0, atol=TOL)
    if region == "Central TP":
        assert center.member_count.eq(5).all()
    return anomalies.assign(**{ENSEMBLE: center.anomaly.to_numpy()})


def series_fit(values, pre_end, post_start):
    early = YEARS <= pre_end
    late = YEARS >= post_start
    pre = linregress(YEARS[early], values[early]).slope
    post = linregress(YEARS[late], values[late]).slope
    return dict(n_pre=int(early.sum()), n_post=int(late.sum()),
                pre_slope=pre, post_slope=post, delta_slope=post - pre)


def analyze():
    combined = []
    checks = []
    r3 = read(R3 / "04_W0_W2_comparison.csv")
    qc1 = read(QC / "01_time_buffer.csv")
    qc1 = qc1[qc1.metric.eq("Central ET final-five annual center")].set_index("scheme")
    s09_center = read(S09 / "split_year_sensitivity_ET_annual_center.csv").set_index("split_year")
    s09_product = read(S09 / "split_year_sensitivity_ET_product.csv").set_index(["split_year", "product"])
    s09_summary = read(S09 / "split_year_sensitivity_ET_summary.csv").set_index("split_year")
    source = {
        "R3": R3 / "04_W0_W2_comparison.csv",
        "QC01": QC / "01_time_buffer.csv",
        "S09 center": S09 / "split_year_sensitivity_ET_annual_center.csv",
        "S09 product": S09 / "split_year_sensitivity_ET_product.csv",
        "S09 summary": S09 / "split_year_sensitivity_ET_summary.csv",
    }

    def compare(fit, archive, region, code, name, key):
        assert archive.get("estimator", archive.get("method", "OLS")) == "OLS"
        error = max(abs(fit[col] - float(archive[col])) for col in SLOPES)
        if error > TOL:
            raise ValueError(f"{region}, {code}, {name}, {key}: archive difference {error:g}")
        for col in ("n_pre", "n_post"):
            if col in archive:
                assert fit[col] == archive[col]
        checks.append(dict(region=region, window=code, series=name, archive=key,
                           source=source[key].relative_to(EXP).as_posix(),
                           max_absolute_slope_error=error, tolerance=TOL, status="PASS"))

    inputs = {region: get_series(region) for region in REGIONS}
    # Hard gate before fitting any alternative time window.
    w2 = {}
    for region, metric in zip(REGIONS, ("TP-wide ET", "Central ET")):
        w2[region] = series_fit(inputs[region][ENSEMBLE].to_numpy(), 1997, 2002)
        locked = r3[r3.scheme.eq("W2") & r3.metric.eq(metric)].iloc[0]
        compare(w2[region], locked, region, "W2/B4", ENSEMBLE, "R3")
        manuscript = (0.88, 0.40, -0.48) if region == "Entire TP" else (1.25, 0.28, -0.97)
        assert tuple(round(w2[region][col], 2) for col in SLOPES) == manuscript
        logging.info("%s W2 verified against R3 and manuscript: %s", region, w2[region])

    for region, metric in zip(REGIONS, ("TP-wide ET", "Central ET")):
        values = inputs[region]
        for family, windows in [("buffer_width", BUFFERS), ("moving_split_no_buffer", SPLITS)]:
            for code, pre_end, post_start in windows:
                for name in PRODUCTS + [ENSEMBLE]:
                    fit = series_fit(values[name].to_numpy(), pre_end, post_start)
                    archives = []
                    if name == ENSEMBLE and code == "B0":
                        archives.append(("R3", r3[r3.scheme.eq("W0") & r3.metric.eq(metric)].iloc[0]))
                    if name == ENSEMBLE and code == "W2/B4":
                        archives.append(("R3", r3[r3.scheme.eq("W2") & r3.metric.eq(metric)].iloc[0]))
                    historical = {"B0": "W0", "B2": "W1", "W2/B4": "W2", "B8/W3": "W3"}
                    if name == ENSEMBLE and region == "Central TP" and code in historical:
                        archives.append(("QC01", qc1.loc[historical[code]]))
                    if family == "moving_split_no_buffer" and region == "Central TP":
                        if name == ENSEMBLE:
                            archives.append(("S09 center", s09_center.loc[post_start]))
                        else:
                            old = s09_product.loc[(post_start, name)]
                            assert old.pre_period == f"1982-{pre_end}" and old.post_period == f"{post_start}-2022"
                            archives.append(("S09 product", old))
                    for key, archive in archives:
                        compare(fit, archive, region, code, name, key)
                    if archives:
                        # Reuse the published numerical values after verifying the same estimand.
                        fit.update({col: float(archives[0][1][col]) for col in SLOPES})
                    combined.append(dict(
                        region=region, family=family, window=code, pre_start=1982, pre_end=pre_end,
                        buffer_start=pre_end + 1 if post_start - pre_end > 1 else "",
                        buffer_end=post_start - 1 if post_start - pre_end > 1 else "",
                        buffer_years=post_start - pre_end - 1, post_start=post_start, post_end=2022,
                        primary_window=code == "W2/B4", series=name,
                        series_type="annual_ensemble_median" if name == ENSEMBLE else "individual_product",
                        estimator="OLS", unit="mm yr-1 (trend in MJJAS total)", **fit,
                        annual_source=(DATA / SERIES[region][0]).relative_to(EXP).as_posix(),
                        verified_archive_sources=" | ".join(source[k].relative_to(EXP).as_posix() for k, _ in archives),
                        result_origin="verified archive" if archives else "refit from locked annual series",
                    ))

    trends = pd.DataFrame(combined)
    baseline = trends[trends.primary_window].set_index(["region", "series"]).delta_slope
    trends["w2_delta_slope"] = [baseline.loc[(r, s)] for r, s in zip(trends.region, trends.series)]
    trends["delta_difference_from_w2"] = trends.delta_slope - trends.w2_delta_slope
    trends["abs_delta_difference_from_w2"] = trends.delta_difference_from_w2.abs()
    trends["same_sign_as_w2"] = np.sign(trends.delta_slope) == np.sign(trends.w2_delta_slope)
    summaries = []
    for (region, family, code), group in trends.groupby(["region", "family", "window"], sort=False):
        center = group[group.series.eq(ENSEMBLE)].iloc[0]
        products = group[~group.series.eq(ENSEMBLE)]
        count = int(products.delta_slope.lt(0).sum())
        assert len(products) == 5
        if region == "Central TP" and family == "moving_split_no_buffer":
            assert count == s09_summary.loc[center.post_start, "negative_product_count"]
        other = trends[trends.window.eq(code) & trends.series.eq(ENSEMBLE) & ~trends.region.eq(region)].iloc[0]
        central = center if region == "Central TP" else other
        entire = center if region == "Entire TP" else other
        summaries.append(dict(
            region=region, family=family, window=code, pre_end=center.pre_end, post_start=center.post_start,
            buffer_years=center.buffer_years, n_pre=center.n_pre, n_post=center.n_post,
            ensemble_pre_slope=center.pre_slope, ensemble_post_slope=center.post_slope,
            ensemble_delta_slope=center.delta_slope, w2_ensemble_delta=center.w2_delta_slope,
            delta_difference_from_w2=center.delta_difference_from_w2,
            abs_delta_difference_from_w2=center.abs_delta_difference_from_w2,
            abs_magnitude_change_vs_w2_pct=100 * (abs(center.delta_slope) / abs(center.w2_delta_slope) - 1),
            same_sign_as_w2=center.same_sign_as_w2, negative_products=count, total_products=5,
            negative_product_fraction=count / 5, nonnegative_products="; ".join(products[products.delta_slope.ge(0)].series),
            central_minus_entire_ensemble_delta=central.delta_slope - entire.delta_slope,
            central_to_entire_abs_delta_ratio=abs(central.delta_slope) / abs(entire.delta_slope)
            if entire.delta_slope else np.nan,
        ))
    for region in REGIONS:
        b0 = trends[trends.region.eq(region) & trends.window.eq("B0")].delta_slope
        s0 = trends[trends.region.eq(region) & trends.window.eq("Split 2000")].delta_slope
        np.testing.assert_allclose(b0, s0, atol=TOL, rtol=0)
    assert len(trends) == 192 and len(summaries) == 32
    return trends, pd.DataFrame(summaries), pd.DataFrame(checks)


def draw(data):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "font.size": 8, "axes.linewidth": 0.7, "axes.labelsize": 8.5,
        "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.facecolor": "white",
    })
    from matplotlib import font_manager as fm
    face = fm.FontProperties(family=["Arial","Nimbus Sans","Liberation Sans","DejaVu Sans"]).get_name()
    plt.rcParams["mathtext.rm"] = face
    wide = face == "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    fig.subplots_adjust(left=.365 if wide else .307, right=0.977, top=0.86, bottom=0.26, wspace=0.12)
    order = [item[0] for item in BUFFERS]
    ticks = np.arange(len(order))
    offsets = [-0.16, -0.16, -0.29, -0.015, 0.15, 0.36]
    lo = min(0, float(data.delta_slope.min()))
    hi = max(0, float(data.delta_slope.max()))
    bounds = (np.floor((lo - .08) * 2) / 2, np.ceil((hi + .08) * 2) / 2)
    major = np.arange(bounds[0], bounds[1] + .01, .5)
    for index, (ax, region) in enumerate(zip(axes, REGIONS)):
        region_data = data[data.region.eq(region)]
        ax.axhspan(1.54, 2.46, color="#E9EEF5", zorder=0)
        ax.axvline(0, color="#6A6A6A", lw=.75, ls=(0, (3, 2)), zorder=1)
        for y in [0.5, 1.5, 2.5, 3.5]:
            ax.axhline(y, lw=.35, color="#DEDEDE", zorder=0)
        for name, mark, color, offset in zip(PRODUCTS + [ENSEMBLE], MARKERS, COLORS, offsets):
            rows = region_data[region_data.series.eq(name)].set_index("window").loc[order]
            ax.scatter(rows.delta_slope, ticks + offset, marker=mark, s=49 if name == ENSEMBLE else 17,
                       c=color, edgecolor="white", linewidth=.45, zorder=3)
        ax.set(xlim=bounds, xticks=major, ylim=(4.52, -.52), yticks=ticks)
        ax.tick_params(direction="out", length=3, width=.7, labelsize=7.5)
        ax.tick_params(axis="y", length=0, labelleft=False)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.text(0, 1.08, chr(ord("a") + index), transform=ax.transAxes, fontsize=10, weight="bold", va="center")
        ax.text(.10, 1.08, region, transform=ax.transAxes, fontsize=9, va="center")
    labels_ax = axes[0]
    headers = blended_transform_factory(fig.transFigure, labels_ax.transAxes)
    rows = blended_transform_factory(fig.transFigure, labels_ax.transData)
    columns = (.015, .146 if wide else .126)
    label_pairs = []
    label_pairs.append([
        fig.text(x, 1.08, text, transform=headers, fontsize=7.5, weight="bold", va="center")
        for x, text in zip(columns, ("Buffer length", "Early / late periods"))
    ])
    for y, (code, pre_end, post_start) in enumerate(BUFFERS):
        width = post_start - pre_end - 1
        primary = code == "W2/B4"
        length = f"{width} yr" + (" (main)" if primary else "")
        periods = f"1982–{pre_end} / {post_start}–2022"
        label_pairs.append([
            fig.text(x, y, text, transform=rows, fontsize=7.5, va="center",
                     weight="bold" if primary else "normal")
            for x, text in zip(columns, (length, periods))
        ])
    fig.text(.642, .145, r"ET Δslope (mm yr$^{-1}$)", ha="center", va="center", fontsize=8.5)
    handles = [
        Line2D([], [], marker=m, color=c, ls="", markersize=7.5 if n == ENSEMBLE else 4.7,
               markeredgewidth=0, label="Annual median" if n == ENSEMBLE else n)
        for n, m, c in zip(PRODUCTS + [ENSEMBLE], MARKERS, COLORS)
    ]
    fig.legend(handles=handles, ncol=6, loc="lower center", bbox_to_anchor=(.51, .023),
               frameon=False, handletextpad=.25, columnspacing=1.05, fontsize=7.5)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    plot_left = labels_ax.bbox.x0
    minimum_gap = renderer.points_to_pixels(3)
    for first, second in label_pairs:
        first_box = first.get_window_extent(renderer)
        second_box = second.get_window_extent(renderer)
        assert first_box.x1 + minimum_gap < second_box.x0
        assert second_box.x1 + minimum_gap < plot_left
    tight = fig.get_tightbbox(renderer)
    width, height = fig.get_size_inches()
    assert tight.x0 >= 0 and tight.y0 >= 0 and tight.x1 <= width and tight.y1 <= height, tight
    extent = Bbox.from_bounds(0, 0, width, height)
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(STEM.with_suffix(suffix), dpi=DPI, bbox_inches=extent)
    plt.close(fig)
    assert "<text " in STEM.with_suffix(".svg").read_text(encoding="utf-8")
    logging.info("Figure exports: %s, shared X limits %s, %s mm × %s mm, %s dpi",
                 STEM, bounds, WIDTH_MM, HEIGHT_MM, DPI)


def write_table_s1(summary):
    split = summary.loc[summary.family.eq("moving_split_no_buffer")]
    np.testing.assert_array_equal(split.pre_end + 1, split.post_start)
    assert split.buffer_years.eq(0).all()
    values = split.pivot(index="post_start", columns="region", values="ensemble_delta_slope").loc[:, REGIONS]
    np.testing.assert_array_equal(values.index, np.arange(1995, 2006))
    ratio = values["Central TP"].abs() / values["Entire TP"].abs()
    expected_ratio = split.loc[split.region.eq("Entire TP")].set_index("post_start")
    np.testing.assert_allclose(ratio, expected_ratio.loc[ratio.index, "central_to_entire_abs_delta_ratio"],
                               atol=TOL, rtol=0)
    headers = ["Dividing year", "Entire TP Δslope (mm yr⁻¹)", "Central TP Δslope (mm yr⁻¹)", "Central/Entire ratio"]
    table = values.assign(ratio=ratio).reset_index().set_axis(headers, axis=1)
    table.to_csv(TABLE_S1_CSV, index=False, float_format="%.15g", encoding="utf-8-sig")
    lines = [
        "**Table S1. Sensitivity of ensemble-median ET trend changes to alternative dividing years without a transition buffer.**",
        "",
        "| " + " | ".join(headers) + " |",
        "| --- | ---: | ---: | ---: |",
    ]
    for year, entire, central, magnitude_ratio in table.itertuples(index=False, name=None):
        slopes = [f"{value:.3f}".replace("-", "−") for value in (entire, central)]
        lines.append(f"| {year} | {slopes[0]} | {slopes[1]} | {magnitude_ratio:.2f} |")
    lines.extend([
        "",
        "The dividing year is the first year in the late fit. For dividing year *s*, "
        "the early and late OLS fits use 1982 through *s* − 1 and *s* through 2022, respectively. "
        "Δslope is the late minus early OLS slope of the annual five-product median anomaly series. "
        "The Central/Entire ratio is the absolute Central TP Δslope divided by the absolute Entire TP Δslope, "
        "calculated before rounding.",
    ])
    TABLE_S1_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logging.info("Reported %d no-buffer dividing years in Table S1.", len(table))



if __name__ == "__main__":
    FIG.mkdir(parents=True,exist_ok=True)
    if "--check" in sys.argv:
        trends, summary, checks = analyze()
        for frame, name in [(trends,"window_trends"),(summary,"window_summary"),(checks,"archive_verification")]:
            frame.to_csv(OUT / (name+".csv"),index=False)
        print(len(checks),"archive comparisons",checks.max_absolute_slope_error.max())
    draw(read(PLOT_DATA))
    write_table_s1(read(SUMMARY))
