# Lagrangian Flux Decomposition (LFD)

Reference implementation and data for the Lagrangian Flux Decomposition model, a statistical ocean model for marine carbon dioxide removal (mCDR) that decomposes air–sea CO₂ flux perturbations along tracer-particle trajectories against a counterfactual baseline.

This repository accompanies **\<paper citation\>**. It is intended for academic reproducibility and research extension; see **Licensing** below for the terms under which each component may be used.

## Contents

```
lfd_model.ipynb          # Distributable notebook: runs the model + compares to reference
lfd_helper.py            # Physics + carbonate-chemistry helpers imported by the notebook
LICENSE                  # Actea Research Source License (ARSL) v1.0 — applies to lfd_model.ipynb
NOTICE                   # Plain-English summary of the three-way license split
README.md                # This file

publication_data/
  scenarios.csv          # case_name -> (location, bgc_variant, flux_mean, flux_std)
  inputs/
    {location}_{bgc}.parquet   # environmental + trajectory data (deduped across flux variants)
  outputs/
    {case_name}.parquet        # reference results, per-trajectory daily flux
```

Eight input files (4 locations × 2 BGC variants) and 16 output files (4 locations × 3 flux levels + 4 alt-BGC cases). Total ≈ 5.8 GB.

## Licensing (three components, three licenses)

| Component | License | Use |
|---|---|---|
| `lfd_model.ipynb` | **[ARSL v1.0](./LICENSE)** (non-commercial source-available) | Academic research only. Commercial use, hosted services, mCDR permitting, and carbon credit workflows require a separate license. |
| `lfd_helper.py` | **MIT** | Use freely; see file header. |
| `publication_data/**` | **[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)** | Non-commercial use with attribution. |

**Read [NOTICE](./NOTICE)** for a plain-English summary. Commercial licensing inquiries: `licensing@actea.earth`.

## Quick start

```bash
# Dependencies
pip install numpy pandas pyarrow matplotlib

# If reading data directly from GCS instead of local:
pip install fsspec gcsfs

# Launch the notebook
jupyter lab lfd_model.ipynb
```

Open `lfd_model.ipynb`, set `CASE` in the config cell (must match a row in `scenarios.csv`), and run all cells. The final cell produces a chart comparing your run's aggregate prior trajectory flux against the reference shipped in `publication_data/outputs/`.

Set `MAX_DAYS = 30` for a quick sanity check. The carbonate system is solved in closed form in `lfd_helper.py` (no external carbonate package): [H+] from TA and DIC via the Munhoven (2013) root estimate with carbonate + borate alkalinity, then pCO2 from the carbonic-acid speciation.

## Model overview

The LFD model takes as inputs:

- per-day environmental conditions along Lagrangian tracer trajectories (temperature, salinity, mixed-layer depth, sea ice, DIC, TA, pCO₂, atmospheric CO₂, wind);
- trajectory positions (lat, lon, depth).

It iteratively updates air–sea flux perturbations caused by alkalinity addition along each trajectory, computing a per-day difference between an intervention case (perturbed carbonate system) and a counterfactual baseline. The per-trajectory daily flux is capped, normalized, and carried forward as state to the next day.

Two Monte Carlo draws per day:

| Variable | Distribution | Role |
|---|---|---|
| `cur_ceiling` | `N(0.87, 0.01)` | Per-trajectory daily-flux uptake ceiling |
| `effective_flux_ratio` | per-case `N(flux_mean, flux_std)` from `scenarios.csv` | Environmental flux scaler |

Different RNG seeds yield different per-day noise. Aggregate total prior flux over the full 4-year run is reproducible across seeds to within ~0.5 % of the reference.

## Reproducibility

Aggregate results (total prior trajectory flux vs. time) should match the reference to the tolerances documented in the paper. Per-trajectory per-day values will differ across seeds — this is expected Monte Carlo behaviour, not a model bug.

To reproduce exactly the results in the paper's figures, use the scenarios and seed recorded in `<paper citation>`.

## Citation

If you use this code or data, please cite:

```
<paper citation>
```

## Contact

- Commercial licensing: `licensing@actea.earth`
- Technical questions / corrections: open an issue, or contact the corresponding author listed in the paper.
