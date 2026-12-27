"""Original F1c display aggregation. Supply remapped monthly ET and mask paths."""
import xarray as xr
def pml_climatology(PML_PATH, TP_MASK_PATH):

    with xr.open_dataset(PML_PATH) as ds:

        et = ds["ET"].sel(
            time=slice("1982-01-01", "2022-12-31")
        )

        # Count valid months independently at every grid cell and year.
        # A cell-year contributes to the climatology only when all 12
        # calendar months are present and valid.
        counts = et.groupby("time.year").count("time")

        annual = (
            et.groupby("time.year")
            .sum("time", skipna=False)
            .where(counts == 12)
        )

        climatology = (
            annual.mean("year", skipna=True).load()
        )

    with xr.open_dataset(TP_MASK_PATH) as ds:
        mask = ds["tp_mask"].astype(bool).load()

    climatology, mask = xr.align(
        climatology,
        mask,
        join="exact",
    )

    return climatology.where(mask)


