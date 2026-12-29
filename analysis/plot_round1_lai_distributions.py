#!/usr/bin/env python3
"""Compare SL2P summer LAI distributions with round-one FATES history."""

import argparse
import calendar
import csv
import math
import re
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OBSERVATIONS = Path("/cluster/work/users/rosief/git/canopy_structure_download/"
                    "products/sl2p/exports/drive")
ARCHIVE = Path("/cluster/work/users/rosief/archive")
RUN_ROOT = Path("/cluster/work/users/rosief/noresm")
START, END = "2020-06-01", "2020-09-01"
BREAKDOWNS = {
    "age": ("FATES_LAI_AP", "FATES_PATCHAREA_AP", "fates_levage", "Patch age"),
    "pft": ("FATES_LAI_PF", "FATES_NOCOMP_PATCHAREA_PF", "fates_levpft", "PFT"),
}


def observation_bins(path, site):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(row["site"] != site or row["start"] != START
                       or row["end_exclusive"] != END for row in rows):
        raise ValueError(f"{path}: unexpected site or observation period")
    coverage = [row for row in rows if row["row_type"] == "coverage"]
    bins = [row for row in rows if row["row_type"] == "lai_bin"]
    if len(coverage) != 1 or len(coverage) + len(bins) != len(rows):
        raise ValueError(f"{path}: expected one coverage row and LAI bins")
    total, valid = (float(coverage[0][name]) for name in ("total_area_m2", "valid_area_m2"))
    if not (math.isfinite(total) and math.isfinite(valid) and 0 < valid <= total):
        raise ValueError(f"{path}: invalid or zero observation coverage")
    intervals = sorted((float(row["lai_lower"]), float(row["lai_upper"]),
                        float(row["area_m2"])) for row in bins)
    if (not intervals or any(not all(math.isfinite(x) for x in item)
                             or item[0] < 0 or item[1] <= item[0] or item[2] <= 0
                             for item in intervals)
            or any(left[1] > right[0] + 1e-8 for left, right in zip(intervals, intervals[1:]))
            or not math.isclose(math.fsum(item[2] for item in intervals), valid,
                                rel_tol=1e-8, abs_tol=0.01)):
        raise ValueError(f"{path}: invalid LAI bins or areas")
    return intervals, valid / total


def observation_curve(intervals):
    total = math.fsum(area for _, _, area in intervals)
    x, y = [0.0], [intervals[0][0]]
    cumulative = 0.0
    for lower, upper, area in intervals:
        x.append(cumulative)
        y.append(lower)
        cumulative += area / total
        x.append(cumulative)
        y.append(upper)
    x[-1] = 1.0
    return np.asarray(x), np.asarray(y)


def latest_summer(restart_date):
    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})-\d{5}", restart_date)
    if not match:
        raise ValueError(f"Invalid restart date: {restart_date}")
    restart = date(*(int(part) for part in match.groups()))
    return restart.year if restart >= date(restart.year, 9, 1) else restart.year - 1


def read_month(path):
    result = {}
    with netCDF4.Dataset(path) as dataset:
        for kind, (lai_name, area_name, dim, _) in BREAKDOWNS.items():
            arrays = []
            for name in (lai_name, area_name):
                variable = dataset[name]
                if variable.dimensions != ("time", dim, "lndgrid") or variable.shape[0] != 1 or variable.shape[2] != 1:
                    raise ValueError(f"{path}: unexpected dimensions for {name}: {variable.dimensions} {variable.shape}")
                array = np.ma.filled(variable[0, :, 0], np.nan).astype(float)
                if not np.isfinite(array).all() or np.any(array < 0):
                    raise ValueError(f"{path}: invalid {name}")
                arrays.append(array)
            labels = np.ma.filled(dataset[dim][:], np.nan).astype(float)
            if labels.shape != arrays[0].shape or not np.isfinite(labels).all():
                raise ValueError(f"{path}: invalid {dim}")
            result[kind] = (labels, *arrays)
    return result


def seasonal_bins(months, days, kind):
    labels = months[0][kind][0]
    if any(not np.array_equal(month[kind][0], labels) for month in months):
        raise ValueError(f"{kind}: inconsistent bin coordinates across months")
    lai = np.average([month[kind][1] for month in months], axis=0, weights=days)
    area = np.average([month[kind][2] for month in months], axis=0, weights=days)
    if np.any((area == 0) & (lai > 1e-10)):
        raise ValueError(f"{kind}: LAI contribution without matching patch area")
    if not 0 < area.sum() <= 1 + 1e-5:
        raise ValueError(f"{kind}: invalid total patch area {area.sum()}")
    return [(float(label), float(value / weight), float(weight))
            for label, value, weight in zip(labels, lai, area) if weight > 0]


def model_curve(bins):
    ordered = sorted(bins, key=lambda item: item[1])
    total = math.fsum(item[2] for item in ordered)
    edges = np.concatenate(([0.0], np.cumsum([item[2] / total for item in ordered])))
    edges[-1] = 1.0
    values = np.asarray([item[1] for item in ordered])
    return edges, np.append(values, values[-1])


def find_history(case, member, year, month, archive, run_root):
    filename = f"{case}.clm2_{member:04d}.h0a.{year:04d}-{month:02d}.nc"
    for path in (archive / case / "lnd" / "hist" / filename, run_root / case / "run" / filename):
        if path.is_file():
            return path
    raise FileNotFoundError(f"{case} instance {member:04d}: missing monthly history {year:04d}-{month:02d}")


def plot(sites, kind, output):
    ncols = min(3, len(sites))
    nrows = math.ceil(len(sites) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2 * ncols, 4.5 * nrows + 1), squeeze=False)
    colors = plt.get_cmap("tab20")
    for ax, site in zip(axes.flat, sites):
        for member in site["members"]:
            x, y = model_curve(member["bins"][kind])
            ax.step(x, y, where="post", color=colors((member["instance"] - 1) % 20),
                    linewidth=1, alpha=0.7, label=member["parameter"].rsplit("_", 1)[-1])
        ax.plot(*observation_curve(site["observation"]), color="black", linestyle="--",
                linewidth=2.5, label="SL2P summer 2020", zorder=5)
        ax.set_title(f"{site['label']} — model summer {site['year']}", loc="left")
        ax.text(0.02, 0.98, f"SL2P valid: {site['coverage']:.1%} of whole cell",
                transform=ax.transAxes, va="top", fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(sites):]:
        ax.set_visible(False)
    fig.supxlabel("Cumulative fraction of represented area", y=0.085)
    fig.supylabel("LAI (m² leaf area per m² ground area)", x=0.015)
    fig.suptitle(f"Round 1 LAI: {BREAKDOWNS[kind][3]}-class means vs SL2P pixel medians",
                 fontsize=16)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Ensemble member and observations", ncol=7,
               loc="lower center", bbox_to_anchor=(0.5, 0), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0.03, 0.11, 1, 0.95))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Restart plotter manifest")
    parser.add_argument("--outdir", type=Path, required=True, help="New output directory")
    parser.add_argument("--observations", type=Path, default=OBSERVATIONS)
    parser.add_argument("--archive-root", type=Path, default=ARCHIVE)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    args = parser.parse_args()
    if args.outdir.exists():
        parser.error(f"Output directory already exists: {args.outdir}")
    with args.manifest.open(newline="") as stream:
        entries = list(csv.DictReader(stream))
    if not entries:
        raise ValueError(f"{args.manifest}: empty manifest")

    sites = {}
    seen = set()
    missing = set()
    history_rows = []
    for entry in entries:
        site, label = entry["site"], entry["case_label"]
        match = re.fullmatch(r"PFT(\d+)_f09_\d+", site)
        if not match:
            raise ValueError(f"{args.manifest}: invalid site {site}")
        instance = int(entry["instance"])
        key = (site, instance)
        if instance <= 0 or key in seen:
            raise ValueError(f"{args.manifest}: invalid or duplicate instance {key}")
        seen.add(key)
        year = latest_summer(entry["restart_date"])
        if site in missing:
            continue
        if site not in sites:
            path = args.observations / f"sl2p_{label}_{START}_{END}.csv"
            if not path.is_file():
                print(f"{site} ({label}): no SL2P export at {path}; skipping site", flush=True)
                missing.add(site)
                continue
            obs, coverage = observation_bins(path, label)
            sites[site] = {"site": site, "label": label, "year": year,
                           "observation": obs, "observation_path": path,
                           "coverage": coverage, "members": []}
        current = sites[site]
        if current["label"] != label or current["year"] != year:
            raise ValueError(f"{args.manifest}: inconsistent label or summer for {site}")
        case = f"{label}_ngc_r1_pft{match[1]}_ninst"
        paths = [find_history(case, instance, year, month, args.archive_root, args.run_root)
                 for month in (6, 7, 8)]
        months = [read_month(path) for path in paths]
        days = [calendar.monthrange(year, month)[1] for month in (6, 7, 8)]
        bins = {kind: seasonal_bins(months, days, kind) for kind in BREAKDOWNS}
        parameter = Path(entry["parameter_file"]).stem
        current["members"].append({"instance": instance, "parameter": parameter, "bins": bins})
        history_rows.extend((site, label, instance, parameter, year, month, path)
                            for month, path in zip((6, 7, 8), paths))
        print(f"{site}: instance {instance:04d}, summer {year}", flush=True)
    if not sites:
        raise ValueError("No sites have SL2P observations")
    sites = list(sites.values())
    mappings = [{m["instance"]: m["parameter"].rsplit("_", 1)[-1]
                 for m in site["members"]} for site in sites]
    if any(mapping != mappings[0] for mapping in mappings[1:]):
        raise ValueError("Instance-to-member suffix mappings differ across sites; cannot use a shared legend")
    args.outdir.mkdir(parents=True)
    with (args.outdir / "model_lai_bins.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("site", "case_label", "instance", "parameter", "model_year",
                         "breakdown", "class", "lai", "site_area_fraction"))
        for site in sites:
            for member in site["members"]:
                for kind, bins in member["bins"].items():
                    for label, lai, area in bins:
                        writer.writerow((site["site"], site["label"], member["instance"],
                                         member["parameter"], site["year"], kind, label, lai, area))
    with (args.outdir / "observation_lai_bins.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("site", "case_label", "source", "valid_fraction_of_whole_cell",
                         "lai_lower", "lai_upper", "area_m2"))
        for site in sites:
            for lower, upper, area in site["observation"]:
                writer.writerow((site["site"], site["label"], site["observation_path"],
                                 site["coverage"], lower, upper, area))
    with (args.outdir / "history_manifest.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("site", "case_label", "instance", "parameter", "year", "month", "history_file"))
        writer.writerows(history_rows)
    for kind in BREAKDOWNS:
        plot(sites, kind, args.outdir / f"round1_lai_{kind}.png")
    print(f"Saved LAI comparisons to {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
