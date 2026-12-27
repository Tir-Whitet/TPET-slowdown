# Reproducibility record

## What was tested

A single offline run with Python 3.10.22 read the staged inputs, checked their SHA-256 digests, and exported Figures 1–8, Figure S1 and Table S1 into a new directory. It did not regenerate gridded analyses from raw products. [The panel manifest](publication_manifest.csv) identifies every direct input. Data filenames below omit the common 04_ prefix where present. The full driver additionally reads the five small tables in `data/checks/` for the pre-existing SI comparisons, and the ET, MFC, transport, decomposition and association tables for numerical checks.

| Item | Script under code/ | Data under data/ | Evidence and limits |
|---|---|---|---|
| 1 | F1.py | F01_validated_context.csv, F01_core5_monthly_ET_climatology.csv, F1_annual.nc, tp_mask_025deg.nc | Annual PML panel, MJJAS fractions 79.99% for P and 71.28% for median ET. Source PNG matches Word. Redraw differs. |
| 2 | F2.py | F2_climate_series.csv, F2_ET_series.csv | v2 artist script. TP OLS +0.875773 to +0.395823, change −0.479950 mm yr⁻¹. Redraw matches source RGB. Word resized. |
| 3 | F3.py | F3_ET_W2_maps.nc, F3_regional_ET_series.csv | Artist layout. Central +1.246226 to +0.278031, change −0.968195 mm yr⁻¹. Redraw matches both Word and source. |
| 4 | F4.py | F4_SWD_Central_series.csv, F4_SWD_W2_maps.nc | SWD variant. F4a uses TPMFD alone. F4f averages TPMFD and CHIRPS changes on common support. SM panels use two products. Source matches Word. Redraw differs. |
| 5 | F5.py | F5_MFC_series.csv, F5_MFC_trends.csv, F5_MFC_W2_map.nc | Regional Theil–Sen change −1.51203 × 10⁻⁷ kg m⁻² s⁻¹ yr⁻¹. Spatial OLS. Redraw differs. Word resized. |
| 6 | F6.py | F6_boundary_geometry.csv, F6_boundary_series.csv, F6_boundary_trends.csv, tp_mask_025deg.nc | v2 layout. OLS East −380.103, South +209.691, North +122.683, West +6.832, Total −40.896 in 10³ kg s⁻¹ yr⁻¹. Redraw matches both. |
| 7 | F7.py | F7_qvn_annual.csv, F7_qvn_trends.csv | East actual −1.120768 and dynamic −1.410985 in 10⁻⁴ kg kg⁻¹ m s⁻¹ yr⁻¹. East time series, East/South/North changes. Redraw differs. Word resized. |
| 8 | F8.py | F8_500hPa_W2_trend_maps.nc, F8_regression.nc, F8_bridge_series.csv, F8_full_record_association.csv, F6_boundary_geometry.csv, tp_mask_025deg.nc | W2 trend map. Full-record regression, standardized series and Pearson r = −0.899068, n = 41. Artist version is the closer of two similar candidates. Redraw differs. Word resized. |
| S1 | SI.py | figure_source_data.csv, F2 and F3 regional inputs for checks | 60 plotted points. Original PNG matches Word. Font fallback changes rendering. |
| Table S1 | SI.py | window_summary.csv, table_s1_dividing_years.csv as reference | All 11 years and 33 numerical entries agree with the SI at its display precision. The generated Markdown uses the earlier caption wording. |

The comparison CSV reports mean absolute 8-bit RGB channel difference, from 0 to 255, with bilinear resizing to Word dimensions where needed. A zero value at identical dimensions indicates RGB equality. File metadata can differ. Word image 3 is a tiny extra object. The figure sequence uses main images 1, 2 and 4–9, and SI image 1. The resized matches are inferences from image comparisons and captions. Historical Matplotlib metadata show 3.10.9 for Figures 2, 3 and 6, 3.10.8 for the other main images and 3.7.5 for S1. Testing used 3.10.9. Fonts, rendering versions and image scaling can affect the result. The exact cause of every difference has not been isolated.

## Statistical checks

`python code/verify.py` reads data only. The regional W2 windows contain 16 and 21 years. The F3 median of product changes can differ from subtraction of the two median slopes. For F4 the displayed precipitation change is −1.40395 mm yr⁻¹. SM, VPD, SWD and wind changes are approximately −0.001476 m³ m⁻³ yr⁻¹, +0.006259 kPa yr⁻¹, −0.24011 W m⁻² yr⁻¹ and +0.051782 m s⁻¹ yr⁻¹.

Regional MFC and the separate boundary Theil–Sen estimates have 95% percentile intervals from three-year circular residual blocks drawn separately in each period. The code refits both segments for every draw. MFC uses 1,000 draws and seed 2026101505. Its interval [−4.15437, +0.61603] × 10⁻⁷ includes zero. Each boundary and the total use 300 draws and seed 2026101506. The total is fitted independently for Theil–Sen. Only OLS changes are additive. A physically consistent boundary comparison does not establish exact closure with area-integrated reanalysis divergence.

For S1, the original comparison logic verifies archived rows to tolerance 10⁻⁹ and retains the corresponding archive values. Other rows use fresh OLS fits to the saved annual anomalies. Across 76 comparisons the largest absolute slope deviation was 2.87 × 10⁻¹³. All 192 pre, post and change triples were checked against the earlier table. The five buffer widths are 0, 2, 4, 6 and 8 years. The first late year moves from 1995 through 2005 for the no-buffer tests. The ratio uses absolute values before rounding. These are overlapping descriptive comparisons.

## Working from upstream inputs

The modules are callable extracts, with no automatic downloads or batch processing. Raw input assembly, quality checks, product-specific file layouts and writing intermediate datasets remain manual. Use the same monthly definitions and verify coordinates, scaling and valid support before passing arrays to a function. Set `TPET_INPUT` before importing the modules, or use `inputs/` at the root. Functions accepting a path take it explicitly. Use `code` as the import root. This example tests the existing geometry without opening raw products.

```sh
cd code
python - <<'PY'
import pandas as pd
from analysis import ordering
faces = pd.read_csv("../data/04_F6_boundary_geometry.csv")
ordered = ordering.add_ordering(faces).sort_values("face_id").reset_index(drop=True)
assert len(ordered) == 164
print(ordered.groupby("macro_boundary").length_m.sum())
PY
```

1. **Grid and ET.** In `analysis/grid.py`, build_grid returns longitude, latitude and edges for 70–110°E and 25–45°N. Use load_tp_geometry on the authorized qingzang shapefile and its sidecars, make_center_mask and cell_area_weights. Use pml_source.merge_pml22_clean on yearly monthly E files and glass_source.merge_glass_hdf_to_nc on the AVHRR-only tree. Both return datasets in memory. Save the scaled 8-day data to a new file for units.glass_monthly(path, "ET", logger). Use units.convert_to_mm_month with MONTHLY_RULES for other products. Supply raw unscaled BESS integers. Standardize arrays to time, lat, lon and apply the native TP mask before remap.aggregate_to_target with TargetGrid(lat, lon, mask). Use a Boolean mask. A monthly file must contain a unique calendar axis.
2. **ET panels.** Use monthly.core_monthly with a DataFrame indexed by product and a processed_file column naming monthly remaps. Use f1_annual.pml_climatology for the annual display, context.context for relief and monthly P, and outline.boundary_rows for vertices. For MJJAS totals call et.annual_mjjas per product. Combine with plateau.PRODUCT_VAR names and year, lat, lon dimensions. Use plateau.tp_series for the TP series. Apply trends.masks to a Boolean TP DataArray and et.area_mean to each annual cube. Assemble Central records with region Central, series_type individual_product, product_or_center, year and ET_MJJAS_mm. Pass them to monthly.regional_anomalies. Use trends.et_maps for the spatial ensemble.
3. **Surface conditions.** Supply TPMFD/{prcp,temp,shum,pres,srad,wind} monthly files ending in _YYYYMM.nc. Use forcing.load_tpmfd_driver and derive_vpd_rh. For F2 use climate.aggregate_months with all 12 or the five warm months and regional.region_series. Read CHIRPS, ERA5-Land and SiTH with supply functions and the input names at the top of supply.py. Align months first. Aggregate via trends.annual_mjjas using sum for precipitation and mean for other fields, then trends.surface. Add shortwave.annual_mjjas and shortwave.swd separately. All seasonal records require five valid months, without gap filling.
4. **MFC and transport.** Use flux.moisture_fields with ERA5 single-level monthly fluxes. Its outputs are time, Qx, Qy and MFC. Construct a time, lat, lon Dataset retaining both sides of the boundary. Compute monthly MFC with mfc.area_series, cosine-latitude weights and the Central mask, then mfc.warm_annual. Map the MJJAS mean using trends.delta_map. Apply boundary.build_faces and annual_transport for signed segment sums. The inward normal is opposite to the outward face normal.
5. **500 hPa.** Use the ordered faces above and decomposition.load_fields with the pressure and surface input names in decomposition.py. Pass ordered faces and returned arrays to build_face_annual then aggregate_macro. At each face take MJJAS means first. Decompose qVₙ − q̄V̄ₙ into q̄V′ₙ, V̄ₙq′ and q′V′ₙ. Average by face length. The diagnostic represents a single level. For broad ERA5 fields (20–140°E, 10–60°N, 205 warm-season months), call circulation.annual_fields, trends.delta_map on the annual 500-hPa fields, and circulation.regress_on_standardized_index on arrays ordered level, year, lat, lon using East dynamic as predictor. Use wind.u500 on normalized monthly winds for the cosine-weighted 25–40°N, 69–105°E rectangle, independent of the TP mask. Use bridge.centered_nine_year for the 33 overlapping centers. Correlations and regressions retain all 41 years and do not establish causation.
6. **Checks.** Use trends.segmented(year, values, "W2", estimator) and bootstrap_delta as in verify.py. SI.py contains the complete sensitivity calculation and the table writer. No upstream recomputation is implicit in a figure redraw.

A complete raw reconstruction requires the exact authorizations, missing HDFs, native data preparation and matching software. Only the documented checks were run. The study did not redistribute station records, external fonts or original shapefiles in this package.
