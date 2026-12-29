# f09 calibration-site screening

For the expanded PFT6 forest screen and preliminary candidates, see the
[new-points plan](../docs/NEW_POINTS_PLAN.md#preliminary-results-17-december-2026).
Reproduce its 250 m Earth Engine screening after authenticating Earth Engine:

```bash
/cluster/work/users/rosief/git/canopy_structure_download/.venv/bin/python \
  site_selection/check_candidate_forest.py \
  --candidates site_selection/candidates_f09_pft6_new_points.csv \
  --domain /cluster/shared/noresm/inputdata/share/domains/domain.lnd.fv0.9x1.25_gx1v7.151020.nc \
  --output site_selection/candidates_f09_pft6_forest_screen_new.csv
```

`worldcover_tree_fraction` is ESA WorldCover 2021 class 10 area divided by
the entire sampled footprint. `echosat_height_ge_5m_fraction` is the area
with ECHOSAT 2020 height at least 5 m divided by that same footprint;
it is not a forest classification. Coverage columns use the same
denominator. All values are approximate 250 m nearest-neighbour samples,
not native-resolution exports. The script requires Earth Engine, netCDF4
and NumPy; the output must not already exist.

[`screen_sites.py`](screen_sites.py) screens the identified 2024 FATES
restart for cells dominated by PFT 2 or PFT 6. The current provisional
results are in [`candidates_f09_85.csv`](candidates_f09_85.csv).
The six currently selected cell centres are recorded in
[`sites_calibration.csv`](sites_calibration.csv); site IDs include the PFT
and one-based restart grid-cell index. Country names describe cell centres.
Turukhansk (PFT2_f09_17173), Cisnes (PFT6_f09_6137), Guemes
(PFT6_f09_6998) and Aysen (PFT6_f09_6126) were removed from the active
selection because they appear not to contain forest, pending further
investigation. Their previous runs, benchmarks and screening records are
retained; the original ten-site shortlist is shown below.

Run from the NGC calibration repository root with Python, NumPy and netCDF4:

```bash
python site_selection/screen_sites.py \
  --restart /cluster/work/users/jessica/wiemip_misc/noresm-fates-f09-wiemip-overshoot-hist_restart.2026-09-14.clm2.r.2024-01-01-00000.nc \
  --landuse /cluster/work/users/jessica/wiemip_misc/LUH2_2023_steadystate_0.9x1.25_c260622.nc \
  --domain /cluster/shared/noresm/inputdata/share/domains/domain.lnd.fv0.9x1.25_gx1v7.151020.nc \
  --min-primary 0.85 --min-pft 0.85 \
  --output site_selection/candidates_f09_85.csv
```

The output must not already exist. Use another filename for a new run or
different thresholds. Use `--pfts 6` to screen only PFT 6, and
`--min-domain-active-fraction` to filter by the supplied reference domain.
The reference-domain filter defaults to zero because that domain has not
yet been confirmed as the one used by the historical run. Run focused tests
with:

```bash
python -m unittest discover -s site_selection -p 'test_*.py'
```

## What the fractions mean

The script validates the 25-patch, 100-cohort-slot fixed-block restart layout
and maps the single active FATES column for each grid cell. For each column:

- `primary_fates_fraction` is the summed area of patches with land-use label
  1 divided by the summed area of all FATES patches.
- `target_in_primary_fraction` is the primary-patch area labelled with the
  target no-competition PFT divided by total primary-patch area. This is the
  PFT dominance threshold. `target_fates_fraction` uses all patch area as its
  denominator instead.
- `populated_target_in_primary_fraction` counts only target-labelled primary
  patches containing at least one cohort. A patch label and a nonzero cohort
  count do not establish crown cover or observational agreement.
- `lu_primary_t0` is `primf + primn` from the first record of the supplied
  steady-state land-use file. Its time-axis interpretation and whether this
  file represents the historical restart's exact land-use input need further
  checking.
- `reference_domain_active_fraction` is the supplied domain's `frac` value;
  `fates_column_weight` is the restart column's weight within its grid cell.
  The reference domain's centres match the restart, but it has not yet been
  confirmed as the domain used for the historical run. Neither field is used
  as an automatic screening threshold.

The first two fractions refer to **modelled FATES patch area**, not the entire
geographic cell. A high score can therefore occur where the reference domain
contains mostly water. These results are candidate model cells, not verified
field sites or confirmed observational coverage. The PFT identifiers and
land-use labels should also be checked against the historical run's actual
configuration and parameter file.

## Current screen

Using at least 85% primary FATES patch area and at least 85% target-PFT area
within primary patches gives **61 PFT 2 cells and one PFT 6 cell**. The PFT 2
original shortlist below is geographically spread across Canada, Finland and Russia.
All five have at least 80% active area in the reference domain. Countries
describe grid-cell centres, checked against Natural Earth country boundaries;
cells may cross borders or include water. PFT identity, the historical domain,
climate inputs and observation coverage still need verification.

| Restart grid cell | Case label | Country | Latitude | Longitude | Primary FATES | PFT 2 in primary | Reference active fraction |
|---|---|---:|---:|---:|---:|---:|
| 15629 | Kenora | Canada | 52.304 | -92.500 | 97.9% | 98.9% | 100.0% |
| 16691 | NorthernLights | Canada | 57.958 | -120.000 | 95.9% | 94.5% | 100.0% |
| 15286 | LacWalker | Canada | 50.419 | -67.500 | 89.4% | 98.4% | 94.7% |
| 17173 | Turukhansk | Russia | 60.785 | 91.250 | 91.3% | 91.4% | 100.0% |
| 17539 | Saarijarvi | Finland | 62.670 | 25.000 | 90.6% | 87.9% | 100.0% |

These one-word case labels are geographic shorthand from reverse geocoding
the cell centres (BigDataCloud, queried 2026-12-16), not verified field
stations or observational sites. Compound place names are concatenated for
use in case names.

Among the 45 qualifying PFT 2 cells with at least 80% reference-domain active
area, 39 centres are in Canada, four in Russia, one in Finland and one is
outside the country polygons. The limited country diversity reflects this
screen and reference domain, not necessarily the global distribution of NET.

## Additional PFT 2 candidates

The 45 PFT 2 cells meeting the 85% primary, 85% PFT 2-in-primary and
80% reference-domain active-area criteria were screened for forest and
product coverage in
[`candidates_f09_pft2_forest_screen.csv`](candidates_f09_pft2_forest_screen.csv).
A subset and the existing sites were also checked for top-layer tree crown
area in the global restart:
[`candidates_f09_pft2_restart_canopy.csv`](candidates_f09_pft2_restart_canopy.csv).
The user approved two geographically separated candidates for the next round:

| Restart grid cell | Latitude | Longitude | Primary FATES | PFT 2 in primary | WorldCover tree | ECHOSAT height >= 5 m | Restart PFT 2 crown |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 15791 | 53.246 | -125.000 | 94.2% | 96.0% | 83.6% | 78.8% | 95.6% |
| 17567 | 62.670 | 60.000 | 99.9% | 87.8% | 93.8% | 91.9% | 87.7% |

Both have 100% reference-domain active fraction and complete sampled CTrees
and ECHOSAT coverage. The existing CRUJRA weights give four-point valid
stencils for both; climate drivers have not been extracted. The crown
fraction is top-layer PFT 2 crown area divided by FATES patch area, not
full-cell observed cover. WorldCover and height fractions use the whole
sampled footprint as described above. These cells are not confirmed field
sites or additions to the round-one active selection. Their
approved centres are recorded in
[`sites_pft2_new_points.csv`](sites_pft2_new_points.csv); case labels remain
blank pending selection of suitable geographic names. The drivers and DATM
user-mods have been prepared as documented in the
[preprocessing guide](../preprocess/README.md#new-pft2-sites). Visual
verification and benchmark downloads remain to be done.

The excluded Turukhansk cell also scores highly on these screens (98.6%
WorldCover tree and 91.4% restart PFT 2 crown), despite its earlier visual
exclusion. The cause of that discrepancy remains unresolved; these screening
metrics alone do not guarantee that a cell is suitable. The reference domain
is also not confirmed to be the historical model domain.

The sole qualifying PFT 6 cell is at 43.822° N, 38.750° E: 88.8% primary
FATES area and 95.5% PFT 6 within primary area. The reference domain marks
only 1.2% of its geographic cell as active, so it is not yet a reliable
candidate for comparing full-cell observations. Confirm the historical
domain before drawing a final conclusion. The current thresholds cannot
provide five PFT 6 sites from this restart.

## Exploratory relaxed PFT 6 screen

After relaxing the criteria, an exploratory screen uses at least **50%**
primary FATES area, **55%** PFT 6 within primary area, and **80%** active
area in the centre-matched reference domain. These are provisional screening
choices, not approved calibration thresholds. They yield seven cells in
[`candidates_f09_pft6_relaxed.csv`](candidates_f09_pft6_relaxed.csv):

| Grid cell | Case label | Latitude | Longitude | Primary FATES | PFT 6 in primary | PFT 6 in all FATES | Reference active |
|---:|---|---:|---:|---:|---:|---:|---:|
| 12460 | Shangluo | 33.455 | 108.750 | 84.0% | 69.9% | 64.2% | 100.0% |
| 6137 | Cisnes | -44.764 | -72.500 | 72.1% | 61.4% | 56.7% | 80.0% |
| 14254 | Kawartha | 44.764 | -78.750 | 59.8% | 59.3% | 48.5% | 100.0% |
| 6998 | Guemes | -24.974 | -65.000 | 62.2% | 56.0% | 47.9% | 100.0% |
| 6126 | Aysen | -45.707 | -72.500 | 54.6% | 62.9% | 51.0% | 100.0% |
| 6927 |  | -25.916 | -65.000 | 54.2% | 57.6% | 48.8% | 100.0% |
| 14420 |  | 45.707 | -76.250 | 52.0% | 58.2% | 49.2% | 100.0% |

These are substantially more mixed than the original target: PFT 6 covers
less than half of all FATES patch area in four cells. Choosing among them
requires checking model PFT identity, observation coverage, land-use
compatibility and geographical independence. The reference domain still needs
to be confirmed against the original simulation. Regenerate the table using
the input paths above with:

```bash
python site_selection/screen_sites.py \
  --restart /cluster/work/users/jessica/wiemip_misc/noresm-fates-f09-wiemip-overshoot-hist_restart.2026-09-14.clm2.r.2024-01-01-00000.nc \
  --landuse /cluster/work/users/jessica/wiemip_misc/LUH2_2023_steadystate_0.9x1.25_c260622.nc \
  --domain /cluster/shared/noresm/inputdata/share/domains/domain.lnd.fv0.9x1.25_gx1v7.151020.nc \
  --pfts 6 --min-primary 0.50 --min-pft 0.55 \
  --min-domain-active-fraction 0.80 \
  --output site_selection/candidates_f09_pft6_relaxed.csv
```
