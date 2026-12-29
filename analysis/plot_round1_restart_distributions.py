#!/usr/bin/env python3
"""Plot canopy-height and biomass distributions for each mapped PPE member."""

import argparse
import csv
import json
import math
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np

from restart_crown_data import read_cohorts


ROOT = Path(__file__).resolve().parents[1]
CASE_ROOT = Path("/cluster/work/users/rosief/noresm3_0_beta31a/cime/scripts/ppe_NGC")
RUN_ROOT = Path("/cluster/work/users/rosief/noresm")
ARCHIVE_ROOT = Path("/cluster/work/users/rosief/archive")
SETTLE_SECONDS = 120
BIOMASS_PRODUCTS = (
    ("CTrees 2020", "ctrees_2020.csv", "#008060", "--"),
    ("ESA CCI 2020", "esa_cci_v6_2020.csv", "#d62728", "--"),
    ("Woods Hole 2000", "gfw_woods_hole_2000.csv", "#0072b2", "--"),
    ("GEDI L4D 2023", "gedi_l4d_v2_2023.csv", "#8c3bb3", "--"),
)


def site_screening_fractions(rows, screen_dir):
    results = {}
    tables = {}
    for row in rows:
        match = re.fullmatch(r"PFT(2|6)_f09_(\d+)", row["site"])
        if not match:
            raise ValueError(f"Unrecognized calibration site ID: {row['site']}")
        pft, grid = int(match[1]), int(match[2])
        if pft not in tables:
            filename = "candidates_f09_85.csv" if pft == 2 else "candidates_f09_pft6_relaxed.csv"
            path = screen_dir / filename
            with path.open(newline="") as stream:
                tables[pft] = list(csv.DictReader(stream))
        matches = [candidate for candidate in tables[pft]
                   if int(candidate["pft"]) == pft
                   and int(candidate["restart_grid_1based"]) == grid]
        if len(matches) != 1:
            raise ValueError(f"{row['site']}: expected one matching screening result, got {len(matches)}")
        candidate = matches[0]
        fraction = float(candidate["target_in_primary_fraction"])
        if (not math.isfinite(fraction) or not 0 <= fraction <= 1
                or not math.isclose(float(candidate["latitude"]), float(row["lat"]), abs_tol=1e-6)
                or not math.isclose(float(candidate["longitude"]), float(row["lon"]), abs_tol=1e-6)):
            raise ValueError(f"{row['site']}: invalid screening fraction or mismatched coordinates")
        results[row["site"]] = (pft, fraction)
    return results


def member_mapping(case_dir):
    mapping = []
    for line in (case_dir / "member_map.txt").read_text().splitlines():
        fields = line.split()
        if len(fields) != 2 or not fields[0].isdigit():
            raise ValueError(f"{case_dir}: invalid member map entry {line!r}")
        member, name = int(fields[0]), fields[1]
        text = (case_dir / f"user_nl_clm_{member:04d}").read_text()
        paths = re.findall(r"^\s*fates_paramfile\s*=\s*['\"]([^'\"]+)['\"]",
                           text, flags=re.MULTILINE | re.IGNORECASE)
        if len(paths) != 1 or Path(paths[0]).name != name or not Path(paths[0]).is_file():
            raise ValueError(f"{case_dir}: parameter mismatch for instance {member:04d}")
        mapping.append((member, Path(paths[0])))
    if not mapping or len({member for member, _ in mapping}) != len(mapping):
        raise ValueError(f"{case_dir}: empty or duplicate member mapping")
    return sorted(mapping)


def latest_common_restarts(case, members, run_root=RUN_ROOT, archive_root=ARCHIVE_ROOT):
    found = {member: {} for member in members}
    for member in members:
        pattern = re.compile(re.escape(case) + rf"\.clm2_{member:04d}\.r\."
                             r"(\d{4}-\d{2}-\d{2}-\d{5})\.nc$")
        glob = f"{case}.clm2_{member:04d}.r.*.nc"
        # Archived files take precedence, as the live run may still be writing.
        sources = ((run_root / case / "run").glob(glob),
                   (archive_root / case / "rest").glob(f"*/{glob}"))
        for source in sources:
            for path in source:
                match = pattern.fullmatch(path.name)
                if match and time.time() - path.stat().st_mtime >= SETTLE_SECONDS:
                    found[member][match[1]] = path
    common = set.intersection(*(set(dates) for dates in found.values()))
    if not common:
        raise FileNotFoundError(f"{case}: no settled restart date common to all mapped members")
    date = max(common)
    return date, {member: found[member][date] for member in members}


# Adapted from FATES_structure_visualization/scripts/plot_global_restart_curves.py.
def model_curve(points, patches):
    area = sum(patch[2] for patch in patches)
    if not np.isfinite(area) or area <= 0:
        raise ValueError("Invalid total patch area")
    points = sorted(points, key=lambda point: (point[4], point[3], point[0], point[1]))
    widths = np.array([point[6] / area for point in points], dtype=float)
    values = np.array([point[4] for point in points], dtype=float)
    if (not np.isfinite(widths).all() or not np.isfinite(values).all()
            or np.any(widths <= 0) or np.any(values < 0)):
        raise ValueError("Invalid cohort values or crown areas")
    cover = float(widths.sum())
    if cover > 1 + 1e-6:
        raise ValueError("Canopy crown area exceeds total patch area")
    if cover > 1:
        widths /= cover
        cover = 1.0
    if not points:
        return np.array([0.0, 1.0]), np.array([0.0, 0.0])
    edges = np.concatenate(([0.0, 1 - cover], 1 - cover + np.cumsum(widths)))
    edges[-1] = 1.0
    return edges, np.concatenate(([0.0], values, [values[-1]]))


def read_pools(path):
    with netCDF4.Dataset(path) as ds:
        result = {}
        for organ in ("struct", "leaf"):
            names = sorted(name for name in ds.variables if name.startswith(f"{organ}_c_val_"))
            if not names:
                raise ValueError(f"{path}: missing {organ} carbon pools")
            result[organ] = sum(np.ma.filled(ds[name][:], np.nan) for name in names)
        result["positions"] = np.flatnonzero(np.ma.filled(ds["fates_CohortsPerPatch"][:], -1) >= 0)
    return result


# Adapted from FATES_structure_visualization/scripts/plot_restart_biomass_sequence.py.
def biomass_sequence(points, patches, pools, fractions):
    patch_areas = {patch[0]: patch[2] for patch in patches}
    area_by_patch = {patch[0]: 0.0 for patch in patches}
    understorey = {patch[0]: 0.0 for patch in patches}
    result = []

    def cohort_carbon(point):
        patch, cohort, _, pft, _, plants, _, _ = point
        index = pools["positions"][patch - 1] + cohort - 1
        mass = float(pools["struct"][index] + pools["leaf"][index])
        if not np.isfinite(mass) or mass < 0:
            raise ValueError(f"Invalid leaf + structural carbon in patch {patch}, cohort {cohort}")
        carbon = mass * fractions[pft - 1] * plants
        if not np.isfinite(carbon):
            raise ValueError(f"Invalid biomass in patch {patch}, cohort {cohort}")
        return carbon

    for point in points:
        if point[7] > 1:
            understorey[point[0]] += cohort_carbon(point) / patch_areas[point[0]]
    for point in points:
        patch, _, _, _, height, _, area, layer = point
        if layer != 1 or area <= 0 or height <= 0:
            continue
        density = cohort_carbon(point) / area
        if not np.isfinite(density):
            raise ValueError(f"Invalid biomass density in patch {patch}")
        area_by_patch[patch] += area
        result.append(point[:4] + (density,) + point[5:])
    for patch, area in area_by_patch.items():
        if area > patch_areas[patch] * (1 + 1e-6):
            raise ValueError(f"Patch {patch}: canopy crown area exceeds patch area")
        if area > patch_areas[patch]:
            scale = patch_areas[patch] / area
            result = [p[:4] + (p[4] / scale,) + p[5:6] + (p[6] * scale,) + p[7:]
                      if p[0] == patch else p for p in result]
    return [p[:4] + (p[4] + understorey[p[0]],) + p[5:] for p in result]


def member_curves(path, param_path):
    before = path.stat()
    points, patches = read_cohorts(path, include_crown=True, include_non_trees=True)
    pools = read_pools(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"{path}: restart changed during read")
    fractions = np.asarray(json.loads(param_path.read_text())["parameters"]["fates_allom_agb_frac"]["data"])
    if (fractions.shape != (15,) or not np.isfinite(fractions).all()
            or np.any((fractions < 0) | (fractions > 1))):
        raise ValueError(f"{param_path}: invalid aboveground fractions")
    canopy = [p for p in points if p[7] == 1 and p[6] > 0 and p[4] > 0]
    return model_curve(canopy, patches), model_curve(
        biomass_sequence(points, patches, pools, fractions), patches)


def observation_curve(rows, site, year, kind, source):
    rows = [row for row in rows if row["site"] == site]
    if not rows or any(row["year"] != str(year) for row in rows):
        raise ValueError(f"{source}: missing site {site} or unexpected year")
    coverage = [row for row in rows if row["row_type"] == "coverage"]
    bin_type = "height_bin" if kind == "height" else "biomass_bin"
    bins = [row for row in rows if row["row_type"] == bin_type]
    if len(coverage) != 1 or len(coverage) + len(bins) != len(rows):
        raise ValueError(f"{source}: invalid coverage or bin rows for {site}")
    total, valid, missing = (float(coverage[0][key]) for key in
                             ("total_area_m2", "valid_area_m2", "missing_area_m2"))
    if (not all(math.isfinite(value) for value in (total, valid, missing))
            or total <= 0 or valid < 0 or missing < -total * 1e-8
            or not math.isclose(valid + missing, total, rel_tol=1e-8)):
        raise ValueError(f"{source}: invalid coverage for {site}")
    lower_key, upper_key = (("height_lower_m", "height_upper_m") if kind == "height"
                            else ("carbon_lower_kg_m2", "carbon_upper_kg_m2"))
    intervals = sorted((float(row[lower_key]), float(row[upper_key]), float(row["area_m2"]))
                       for row in bins)
    if (any(not all(math.isfinite(value) for value in interval)
            or interval[1] <= interval[0] or interval[2] <= 0 for interval in intervals)
            or any(left[1] > right[0] + 1e-8 for left, right in zip(intervals, intervals[1:]))
            or not math.isclose(math.fsum(item[2] for item in intervals), valid,
                                rel_tol=1e-8, abs_tol=0.01)):
        raise ValueError(f"{source}: invalid bins or bin areas for {site}")
    if valid == 0:
        return None, valid / total
    x, y = [0.0], [intervals[0][0]]
    cumulative = 0.0
    for lower, upper, area in intervals:
        x.append(cumulative)
        y.append(lower)
        cumulative += area / valid
        x.append(cumulative)
        y.append(upper)
    x[-1] = 1.0
    return (np.asarray(x), np.asarray(y)), valid / total


def load_observations(benchmarks, site_ids):
    observations = {site: {"height": [], "biomass": []} for site in site_ids}
    for site in site_ids:
        path = benchmarks / "echosat_2020" / f"echosat_{site}_2020.csv"
        with path.open(newline="") as stream:
            curve, coverage = observation_curve(list(csv.DictReader(stream)), site, 2020, "height", path)
        observations[site]["height"].append(("ECHOSAT 2020", "#0072b2", "--", curve, coverage))
    for name, filename, color, style in BIOMASS_PRODUCTS:
        path = benchmarks / filename
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        year = int(name.rsplit(" ", 1)[-1])
        for site in site_ids:
            curve, coverage = observation_curve(rows, site, year, "biomass", path)
            observations[site]["biomass"].append((name, color, style, curve, coverage))
    return observations


def plot(sites, kind, output):
    ncols = min(3, len(sites))
    nrows = math.ceil(len(sites) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.3 * ncols, 4.5 * nrows + 1), squeeze=False)
    colors = plt.get_cmap("tab20")
    for ax, site in zip(axes.flat, sites):
        for member, parameter, height, biomass, _ in site["members"]:
            x, y = height if kind == "height" else biomass
            ax.step(x, y, where="post", color=colors((member - 1) % 20),
                    linewidth=1.0, alpha=0.65, label=f"{parameter.stem.rsplit('_', 1)[-1]}")
        for name, color, style, curve, _ in site["observations"][kind]:
            if curve is not None:
                ax.plot(*curve, color=color, linestyle=style, linewidth=2.5, label=name, zorder=5)
        coverage = [f"{name.split()[0]} {fraction:.0%}"
                    for name, _, _, _, fraction in site["observations"][kind]]
        coverage_text = "  ".join(coverage[:2])
        if len(coverage) > 2:
            coverage_text += "\n" + "  ".join(coverage[2:])
        ax.text(0.02, 0.98, f"Observed coverage: {coverage_text}", transform=ax.transAxes,
                va="top", fontsize=7)
        pft, fraction = site["screening"]
        ax.set_title(f"{site['label']}, {site['country']}  ·  {site['date'][:10]}\n"
                     f"2024 screen: PFT {pft} = {fraction:.1%} of primary area",
                     loc="left", fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(sites):]:
        ax.set_visible(False)
    fig.supxlabel("Cumulative fraction: model patch area / valid observed area", y=0.085)
    fig.supylabel("Canopy height (m)" if kind == "height"
                  else "Aboveground biomass carbon density (kg C m$^{-2}$)", x=0.015)
    fig.suptitle(f"Round 1: {'canopy height' if kind == 'height' else 'aboveground biomass'}"
                 " · latest common restart at each site", fontsize=18)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Parameter members and observations", ncol=7,
               loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0.03, 0.11, 1, 0.96))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True, help="New output directory")
    parser.add_argument("--sites", type=Path, default=ROOT / "site_selection/sites_calibration.csv")
    parser.add_argument("--case-root", type=Path, default=CASE_ROOT)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--archive-root", type=Path, default=ARCHIVE_ROOT)
    parser.add_argument("--benchmarks", type=Path, default=ROOT / "benchmarks")
    parser.add_argument("--screen-dir", type=Path, default=ROOT / "site_selection",
                        help="Directory containing the site-selection screening CSVs")
    parser.add_argument("--manifest", type=Path, help="Reuse exact restart and parameter paths from a prior plot")
    args = parser.parse_args()
    if args.outdir.exists():
        parser.error(f"Output directory already exists: {args.outdir}")
    with args.sites.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (not rows or len({row["site"] for row in rows}) != len(rows)
            or len({row["case_label"] for row in rows}) != len(rows)
            or any(not row.get("country") or not row.get("case_label") for row in rows)):
        raise ValueError("Expected nonempty, uniquely labelled calibration sites with countries")
    saved = {}
    if args.manifest:
        selected = {row["site"] for row in rows}
        ignored = set()
        with args.manifest.open(newline="") as stream:
            for entry in csv.DictReader(stream):
                if entry["site"] not in selected:
                    ignored.add(entry["site"])
                    continue
                key = (entry["site"], int(entry["instance"]))
                if key in saved:
                    raise ValueError(f"{args.manifest}: duplicate {key}")
                saved[key] = entry
        if ignored:
            print(f"{args.manifest}: ignoring unselected sites: {', '.join(sorted(ignored))}", flush=True)
    screening = site_screening_fractions(rows, args.screen_dir)
    observations = load_observations(args.benchmarks, [row["site"] for row in rows])
    sites = []
    for row in rows:
        pft = row["site"].split("_")[0].lower()
        case = f"{row['case_label']}_ngc_r1_{pft}_ninst"
        case_dir = args.case_root / case
        mapping = member_mapping(case_dir)
        if args.manifest:
            entries = [saved.pop((row["site"], member)) for member, _ in mapping]
            dates = {entry["restart_date"] for entry in entries}
            if (len(dates) != 1
                    or any(entry["case_label"] != row["case_label"]
                           or Path(entry["parameter_file"]) != param
                           for entry, (_, param) in zip(entries, mapping))):
                raise ValueError(f"{args.manifest}: inconsistent mapping for {case}")
            date = dates.pop()
            paths = {member: Path(entry["restart_file"])
                     for entry, (member, _) in zip(entries, mapping)}
        else:
            date, paths = latest_common_restarts(case, [member for member, _ in mapping],
                                                 args.run_root, args.archive_root)
        members = []
        for member, param in mapping:
            height, biomass = member_curves(paths[member], param)
            members.append((member, param, height, biomass, paths[member]))
        sites.append({"label": row["case_label"], "site": row["site"], "country": row["country"],
                      "date": date, "members": members, "observations": observations[row["site"]],
                      "screening": screening[row["site"]]})
        print(f"{case}: {date}, {len(members)} members", flush=True)
    if saved:
        raise ValueError(f"{args.manifest}: unexpected members: {sorted(saved)}")
    labels = [[p.stem.rsplit("_", 1)[-1] for _, p, *_ in site["members"]] for site in sites]
    if any(label != labels[0] for label in labels[1:]):
        raise ValueError("Member numbers differ across sites; cannot use a shared legend")
    args.outdir.mkdir(parents=True)
    for kind in ("height", "biomass"):
        plot(sites, kind, args.outdir / f"round1_latest_{kind}.png")
    with (args.outdir / "restart_manifest.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("site", "case_label", "restart_date", "instance", "parameter_file", "restart_file"))
        for site in sites:
            for member, param, _, _, restart in site["members"]:
                writer.writerow((site["site"], site["label"], site["date"], member, param, restart))
    print(f"Saved plots and restart manifest to {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
