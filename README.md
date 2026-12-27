# TPET slowdown

Reproduction materials for *A Slowdown in the Increase of Warm-Season Evapotranspiration over a Warming and Wetting Tibetan Plateau*, prepared for JGR: Atmospheres. The analysis compares regional evapotranspiration (ET), surface conditions, moisture transport and 500-hPa circulation.

**Review copy.** The December 27, 2026 manuscript and supplement are the reference. Publication and data redistribution are pending. The local data directory is excluded from Git. A code-only checkout requires the separately cleared data bundle before rendering. No public archive DOI has been assigned here.

## Study design

The record spans 1982–2022. For May–September (MJJAS), ordinary least squares (OLS) fits usually compare 1982–1997 and 2002–2022. The 1998–2001 buffer remains in climatologies, centering and full-record associations. W2 denotes this comparison. The reported change equals the late slope minus the early slope. The year 2000 is a diagnostic reference.

Plateau statistics use area weighting on a 0.25° land grid. Central TP intersects the TP mask with 82°E ≤ longitude < 90°E. For PML2.2, GLASS-A, ERA5-Land, BESSv2 and GLEAM4.2a, center each product's regional series on its own 41-year mean and take the median each year. Figure 3 maps take medians across product-specific pixel slopes or slope differences. Figure 5 uses Theil–Sen for the regional series and pixel OLS for the map. Figure 6 separates additive OLS changes from uncertainty diagnostics.

## Reproduce the figures

Use Python 3.10 in an isolated environment. Install the packages listed in [requirements.txt](requirements.txt). The full list covers the upstream readers as well. HDF4 and geospatial libraries may need platform-specific builds. The rendering path uses NumPy, SciPy, pandas, Matplotlib, xarray, netCDF4 and Pillow. Versions reflect the tested environment. The original images span several Matplotlib releases.

Place the authorized figure-ready files under `data/` with the paths in [data.sha256](data.sha256). Do not place raw files there. Run from the repository root with an empty output directory.

```sh
python -m pip install -r requirements.txt
python run.py --out build
```

The driver verifies every input digest, checks regional estimates and intervals, renders nine figures in PNG, PDF and SVG, and generates Table S1 in CSV and Markdown. Outputs also include sensitivity and verification tables. Change the output name for another run. For individual exports use `python code/F4.py` or `python code/SI.py --check`. The individual scripts use `build/` or the directory set by `TPET_OUTPUT` and may replace earlier test exports there. Keep assertions enabled.

## Files and scope

- [publication_manifest.csv](publication_manifest.csv) lists each panel and table with its direct inputs, original script, method and verification status. Paths into the Word packages are evidence locators. The manuscripts are excluded.
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md) gives the results, statistical definitions and manual upstream workflow. [DATA_SOURCES.md](DATA_SOURCES.md) lists provider access, conversions, uncertainties and rights.
- `code/` contains the renderers, regional checks and sensitivity analysis. `code/analysis/` contains selected computation functions. Source archives, access credentials and downloads are excluded.
- [source_index.csv](source_index.csv) maps files to their source basenames and hashes. [variables.csv](variables.csv) describes spatial data. [render_comparison.csv](render_comparison.csv) separates manuscript matching from redraw differences. [CHANGES.md](CHANGES.md) records adaptations.

All ten presentation items were regenerated locally from the staged data. Pixel identity varies. Raw-to-result execution was not tested. Two original AVHRR HDF files were absent even though their dates exist in the merged series. The provider provenance of the BESS extension, the boundary terms and the manuscript description of precipitation panel 4f need review. Use [CITATION.cff](CITATION.cff) as draft metadata only. The author-owned source code is licensed under the [MIT License](LICENSE).
