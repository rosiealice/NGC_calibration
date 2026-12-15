#!/usr/bin/env python3
"""Screen a fixed-block FATES restart for primary-land PFT-dominated cells."""

import argparse
import csv
from pathlib import Path

import netCDF4
import numpy as np


PATCHES_PER_COLUMN = 25
SLOTS_PER_PATCH = 100
SLOTS_PER_COLUMN = PATCHES_PER_COLUMN * SLOTS_PER_PATCH
PRIMARY = 1
TARGET_PFTS = (2, 6)
BATCH_COLUMNS = 1000
FRACTION_TOLERANCE = 1e-8


def fraction(value):
    value = float(value)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("fraction must be between 0 and 1")
    return value


def validate_layout(counts, patch_counts):
    expected_shape = (len(patch_counts), PATCHES_PER_COLUMN, SLOTS_PER_PATCH)
    if counts.shape != expected_shape:
        raise ValueError(f"Unexpected cohort-count shape: {counts.shape}")
    expected = np.arange(PATCHES_PER_COLUMN)[None, :] < patch_counts[:, None]
    starts = counts[:, :, 0]
    if (not np.array_equal(starts >= 0, expected)
            or np.any(starts[expected] > SLOTS_PER_PATCH)
            or np.any(counts[:, :, 1:] >= 0)):
        raise ValueError("Unsupported patch/cohort slot layout")
    return expected


def summarize_patches(areas, land_use, pft, cohort_counts, valid, target):
    if (np.any(~np.isfinite(areas[valid])) or np.any(areas[valid] <= 0)
            or np.any((land_use[valid] < 0) | (land_use[valid] > 5))
            or np.any((pft[valid] < 0) | (pft[valid] > 15))):
        raise ValueError("Invalid patch area, land-use label or PFT label")
    area = np.where(valid, areas, 0)
    total = area.sum(axis=1)
    primary = np.where(land_use == PRIMARY, area, 0).sum(axis=1)
    target_primary = np.where((land_use == PRIMARY) & (pft == target), area, 0).sum(axis=1)
    target_all = np.where(pft == target, area, 0).sum(axis=1)
    populated = np.where(
        (land_use == PRIMARY) & (pft == target) & (cohort_counts > 0), area, 0
    ).sum(axis=1)
    return (
        primary / total,
        target_all / total,
        np.divide(target_primary, primary, out=np.zeros_like(primary), where=primary > 0),
        np.divide(populated, primary, out=np.zeros_like(primary), where=primary > 0),
    )


def grid_values(restart, landuse, domain, active):
    grid = np.ma.filled(restart["cols1d_gridcell_index"][:], -1)[active].astype(int) - 1
    latitudes = np.ma.filled(restart["grid1d_lat"][:], np.nan)
    longitudes = np.ma.filled(restart["grid1d_lon"][:], np.nan)
    if (np.any(grid < 0) or np.any(grid >= len(latitudes))
            or len(np.unique(grid)) != len(grid)):
        raise ValueError("Invalid or non-unique FATES column-to-grid mapping")
    lat = latitudes[grid]
    lon = (longitudes[grid] + 180) % 360 - 180
    i = np.ma.filled(restart["grid1d_ixy"][:], 0)[grid].astype(int) - 1
    j = np.ma.filled(restart["grid1d_jxy"][:], 0)[grid].astype(int) - 1
    lu_lat = np.ma.filled(landuse["lat"][:], np.nan)
    lu_lon = np.ma.filled(landuse["lon"][:], np.nan)
    if np.any(i < 0) or np.any(i >= len(lu_lon)) or np.any(j < 0) or np.any(j >= len(lu_lat)):
        raise ValueError("Restart grid indices are outside the land-use grid")
    if (not np.allclose(lu_lat[j], lat, atol=1e-6, rtol=0)
            or not np.allclose((lu_lon[i] - lon + 180) % 360 - 180, 0, atol=1e-6, rtol=0)):
        raise ValueError("Restart and land-use grid centres do not match")
    domain_lat = np.ma.filled(domain["yc"][:], np.nan)
    domain_lon = np.ma.filled(domain["xc"][:], np.nan)
    if domain_lat.shape != (len(lu_lat), len(lu_lon)) or domain_lon.shape != domain_lat.shape:
        raise ValueError("Reference domain shape does not match the land-use grid")
    if (not np.allclose(domain_lat[j, i], lat, atol=1e-6, rtol=0)
            or not np.allclose((domain_lon[j, i] - lon + 180) % 360 - 180, 0, atol=1e-6, rtol=0)):
        raise ValueError("Restart and reference domain centres do not match")
    active_fraction = np.ma.filled(domain["frac"][:], np.nan)[j, i]
    lu_primary = np.ma.filled(landuse["primf"][0, :, :] + landuse["primn"][0, :, :], np.nan)[j, i]
    column_weight = np.ma.filled(restart["cols1d_wtxy"][:], np.nan)[active]
    return grid, i, j, lat, lon, active_fraction, lu_primary, column_weight


def screen(restart, landuse, domain, min_primary, min_pft, targets=TARGET_PFTS,
           min_active_fraction=0):
    patch_counts = np.ma.filled(restart["fates_PatchesPerSite"][:], 0)
    if np.any((patch_counts < 0) | (patch_counts > PATCHES_PER_COLUMN)):
        raise ValueError("Invalid patch count per column")
    active = np.flatnonzero(patch_counts > 0)
    if not len(active) or len(restart.dimensions["cohort"]) != len(active) * SLOTS_PER_COLUMN:
        raise ValueError("Unsupported FATES cohort-block layout")
    grid, i, j, lat, lon, active_frac, lu_primary, column_weight = grid_values(
        restart, landuse, domain, active
    )
    rows = []
    for first in range(0, len(active), BATCH_COLUMNS):
        last = min(first + BATCH_COLUMNS, len(active))
        start, stop = first * SLOTS_PER_COLUMN, last * SLOTS_PER_COLUMN
        counts = np.ma.filled(restart["fates_CohortsPerPatch"][start:stop], -1)
        counts = counts.reshape(last - first, PATCHES_PER_COLUMN, SLOTS_PER_PATCH)
        valid = validate_layout(counts, patch_counts[active[first:last]])
        patch_counts_at_start = counts[:, :, 0]

        def patch_field(name, fill):
            return np.ma.filled(restart[name][start:stop:SLOTS_PER_PATCH], fill).reshape(
                last - first, PATCHES_PER_COLUMN
            )

        areas = patch_field("fates_area", np.nan)
        land = patch_field("fates_patchdistturbcat", -1)
        pft = patch_field("fates_nocomp_pft_label", -1)
        for target in targets:
            primary, target_all, target_primary, populated = summarize_patches(
                areas, land, pft, patch_counts_at_start, valid, target
            )
            for offset in np.flatnonzero((primary >= min_primary) & (target_primary >= min_pft)):
                k = first + offset
                if (not np.isfinite([active_frac[k], lu_primary[k], column_weight[k]]).all()
                        or not -FRACTION_TOLERANCE <= active_frac[k] <= 1 + FRACTION_TOLERANCE
                        or not -FRACTION_TOLERANCE <= lu_primary[k] <= 1 + FRACTION_TOLERANCE
                        or not -FRACTION_TOLERANCE <= column_weight[k] <= 1 + FRACTION_TOLERANCE):
                    raise ValueError(f"Invalid grid or land-use fractions for restart cell {grid[k] + 1}")
                if active_frac[k] < min_active_fraction:
                    continue
                rows.append((
                    target, int(grid[k]) + 1, int(i[k]) + 1, int(j[k]) + 1,
                    float(lat[k]), float(lon[k]), float(primary[offset]),
                    float(target_all[offset]), float(target_primary[offset]),
                    float(populated[offset]), float(active_frac[k]), float(column_weight[k]),
                    float(lu_primary[k]),
                ))
    return sorted(rows, key=lambda row: (row[0], -min(row[6], row[8]), row[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restart", type=Path, required=True)
    parser.add_argument("--landuse", type=Path, required=True)
    parser.add_argument("--domain", type=Path, required=True,
                        help="Reference f09 domain; confirm it matches the run")
    parser.add_argument("--min-primary", type=fraction, default=0.85)
    parser.add_argument("--min-pft", type=fraction, default=0.85,
                        help="Target PFT area divided by primary patch area")
    parser.add_argument("--pfts", nargs="+", type=int, choices=TARGET_PFTS, default=TARGET_PFTS)
    parser.add_argument("--min-domain-active-fraction", type=fraction, default=0,
                        help="Minimum active fraction in the supplied reference domain")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.pfts)) != len(args.pfts):
        parser.error("--pfts must not contain duplicates")
    with netCDF4.Dataset(args.restart) as restart, netCDF4.Dataset(args.landuse) as landuse, \
            netCDF4.Dataset(args.domain) as domain:
        rows = screen(restart, landuse, domain, args.min_primary, args.min_pft, args.pfts,
                      args.min_domain_active_fraction)
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "pft", "restart_grid_1based", "f09_i_1based", "f09_j_1based", "latitude",
            "longitude", "primary_fates_fraction", "target_fates_fraction",
            "target_in_primary_fraction", "populated_target_in_primary_fraction",
            "reference_domain_active_fraction", "fates_column_weight", "lu_primary_t0",
        ))
        writer.writerows(rows)
    for target in args.pfts:
        print(f"PFT {target}: {sum(row[0] == target for row in rows)} cells")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
