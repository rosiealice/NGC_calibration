#!/usr/bin/env python3
"""Summarize observed and modelled height and biomass within area quartiles."""

import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np

from plot_round1_restart_distributions import ROOT, load_observations, member_curves
from round1_gpp_rmse_emulator import read_rows
from round1_rmse_emulator import PARAMETERS, read_key


def quartile_statistics(curve, *, linear):
    """Integrate an inverse-CDF curve over four equal-area quartiles."""
    x, y = (np.asarray(values, dtype=float) for values in curve)
    if (x.ndim != 1 or len(x) < 2 or y.shape != x.shape
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or x[0] != 0 or x[-1] != 1 or np.any(np.diff(x) < 0)
            or np.any(np.diff(y) < 0)):
        raise ValueError("Invalid inverse-CDF curve")
    results = []
    for q in range(4):
        lower, upper = q / 4, (q + 1) / 4
        left, right = np.maximum(x[:-1], lower), np.minimum(x[1:], upper)
        mask = (x[1:] > x[:-1]) & (right > left)
        width = right[mask] - left[mask]
        if not math.isclose(math.fsum(width), 0.25, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"Quartile {q + 1} does not cover one quarter of the area")
        start = y[:-1][mask]
        end = start.copy()
        if linear:
            dx = x[1:][mask] - x[:-1][mask]
            dy = y[1:][mask] - start
            end = start + dy * (right[mask] - x[:-1][mask]) / dx
            start = start + dy * (left[mask] - x[:-1][mask]) / dx
        segment_mean = (start + end) / 2
        mean = float(np.dot(width, segment_mean) / 0.25)
        variance = float(np.dot(width, (segment_mean - mean) ** 2 + (end - start) ** 2 / 12) / 0.25)
        results.append({"quartile": q + 1, "lower": float(start[0]), "upper": float(end[-1]),
                        "mean": mean, "spatial_sd": math.sqrt(variance)})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, default=ROOT / "benchmarks")
    parser.add_argument("--outdir", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.outdir.exists():
        parser.error(f"Output directory already exists: {args.outdir}")
    entries = read_rows(args.manifest)
    sites, labels, members = {}, {}, set()
    for row in entries:
        site = row["site"]
        match = re.fullmatch(r"PFT(\d+)_f09_\d+", site)
        parameter = Path(row["parameter_file"])
        instance = int(row["instance"])
        if (not match or instance <= 0 or (site, instance) in members
                or (site in labels and labels[site] != row["case_label"])):
            raise ValueError(f"Invalid or duplicate manifest member: {site}, {instance}")
        members.add((site, instance))
        labels[site] = row["case_label"]
        sites[site] = int(match[1])
    observations = load_observations(args.benchmarks, list(sites))

    observation_rows, biomass_means = [], []
    for site, site_observations in observations.items():
        for variable, products in site_observations.items():
            available = []
            for name, _, _, curve, coverage in products:
                if curve is None:
                    print(f"{site}: {name} has no coverage; excluding it", flush=True)
                    continue
                stats = quartile_statistics(curve, linear=True)
                available.append((name, stats))
                for item in stats:
                    observation_rows.append((sites[site], site, labels[site], variable, name, coverage,
                                             item["quartile"], item["lower"], item["upper"],
                                             item["mean"], item["spatial_sd"]))
            if not available:
                raise ValueError(f"{site}: no available {variable} observations")
            if variable == "biomass":
                for q in range(4):
                    biomass_means.append((sites[site], site, labels[site], q + 1, len(available),
                                          ";".join(name for name, _ in available),
                                          math.fsum(stats[q]["mean"] for _, stats in available) / len(available)))

    keys, model_rows, site_parameters = {}, [], set()
    for row in entries:
        site, parameter = row["site"], Path(row["parameter_file"])
        if (site, parameter.stem) in site_parameters:
            raise ValueError(f"{site}: duplicate parameter {parameter.stem}")
        site_parameters.add((site, parameter.stem))
        key_path = parameter.parent / f"{parameter.stem.rsplit('_', 1)[0]}_key.csv"
        if key_path not in keys:
            keys[key_path] = read_key(key_path)
        quantiles = keys[key_path][parameter.stem]
        if (quantiles.shape != (len(PARAMETERS),) or not np.isfinite(quantiles).all()
                or np.any((quantiles < 0) | (quantiles > 1))):
            raise ValueError(f"Invalid parameter quantiles for {parameter}")
        curves = member_curves(Path(row["restart_file"]), parameter)
        for variable, curve in zip(("height", "biomass"), curves):
            for item in quartile_statistics(curve, linear=False):
                model_rows.append((sites[site], site, labels[site], int(row["instance"]), parameter.stem,
                                   *quantiles, row["restart_file"], variable, item["quartile"],
                                   item["lower"], item["upper"], item["mean"], item["spatial_sd"]))
        print(f"{site} {parameter.stem}: calculated model quartile summaries", flush=True)

    args.outdir.mkdir(parents=True)
    with (args.outdir / "observation_quartiles.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pft", "site", "case_label", "variable", "product", "valid_area_fraction",
                         "quartile", "lower", "upper", "mean", "within_quartile_spatial_sd"))
        writer.writerows(observation_rows)
    with (args.outdir / "biomass_product_mean_quartiles.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pft", "site", "case_label", "quartile", "product_count", "products", "mean"))
        writer.writerows(biomass_means)
    with (args.outdir / "model_quartiles.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pft", "site", "case_label", "instance", "parameter",
                         *(f"{name}_quantile" for name in PARAMETERS), "restart_file",
                         "variable", "quartile", "lower", "upper", "mean", "within_quartile_spatial_sd"))
        writer.writerows(model_rows)
    print(f"Saved quartile comparisons to {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
