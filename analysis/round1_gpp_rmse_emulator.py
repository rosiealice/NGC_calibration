#!/usr/bin/env python3
"""Score GPP by site and emulate mean site error for each round-one PFT."""

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from plot_round1_lai_distributions import latest_summer
from round1_rmse_emulator import PARAMETERS, factors, read_key


PRODUCTS = ("fluxcom", "wecann")


def upper_tail_rmse(values, areas, fraction, model):
    """Area-weighted RMSE over the highest-GPP fraction, splitting the boundary pixel."""
    values, areas = np.asarray(values, dtype=float), np.asarray(areas, dtype=float)
    if (values.ndim != 1 or values.size == 0 or areas.shape != values.shape
            or not np.isfinite(values).all() or not np.isfinite(areas).all()
            or np.any(areas <= 0) or not math.isfinite(fraction)
            or not 0 < fraction <= 1 or not math.isfinite(model)):
        raise ValueError("Invalid FLUXCOM values, areas, target fraction or model GPP")
    order = np.argsort(-values, kind="stable")
    values, areas = values[order], areas[order]
    target_area = fraction * math.fsum(areas)
    previous = np.concatenate(([0.0], np.cumsum(areas[:-1])))
    retained = np.clip(target_area - previous, 0, areas)
    total = math.fsum(retained)
    if not math.isclose(total, target_area, rel_tol=1e-12):
        raise ValueError("FLUXCOM retained area differs from target")
    rmse = math.sqrt(float(np.dot(retained, (values - model) ** 2)) / total)
    mean = float(np.dot(retained, values) / total)
    cutoff = float(values[np.flatnonzero(retained > 0)[-1]])
    return rmse, mean, cutoff


def fit_gp(x, y, seed):
    """Fit a GP to RMSE; LOO holds the full-data kernel hyperparameters fixed."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (x.ndim != 2 or x.shape[1] != len(PARAMETERS) or x.shape[0] < 5
            or y.shape != (len(x),) or not np.isfinite(x).all()
            or not np.isfinite(y).all() or np.any((x < 0) | (x > 1))
            or np.any(y < 0) or len(np.unique(x, axis=0)) != len(x)):
        raise ValueError("Invalid GP training parameters or RMSE values")
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * RBF(np.full(x.shape[1], 0.5), (0.05, 100.0))
              + WhiteKernel(1e-2, (1e-6, 1.0)))
    gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=10,
                                  random_state=seed).fit(x, y)
    loo = np.empty_like(y)
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        fixed = GaussianProcessRegressor(gp.kernel_, normalize_y=True, optimizer=None)
        loo[i] = fixed.fit(x[keep], y[keep]).predict(x[i:i + 1])[0]
    denominator = np.sum((y - y.mean()) ** 2)
    r2 = None if denominator == 0 else float(1 - np.sum((loo - y) ** 2) / denominator)
    return gp, r2


def read_rows(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{path}: no data rows")
    return rows


def load_inputs(manifest_path, gpp_dir):
    entries = {}
    for entry in read_rows(manifest_path):
        site = entry["site"]
        match = re.fullmatch(r"PFT(\d+)_f09_\d+", site)
        instance = int(entry["instance"])
        key = (site, instance)
        if not match or instance <= 0 or key in entries:
            raise ValueError(f"{manifest_path}: invalid or duplicate member {key}")
        entries[key] = {"site": site, "label": entry["case_label"],
                        "instance": instance, "pft": int(match[1]),
                        "parameter_path": Path(entry["parameter_file"]),
                        "year": latest_summer(entry["restart_date"])}

    history = defaultdict(set)
    for row in read_rows(gpp_dir / "history_manifest.csv"):
        key = (row["site"], int(row["instance"]))
        if key not in entries:
            raise ValueError(f"History manifest: unexpected member {key}")
        entry = entries[key]
        month = int(row["month"])
        if (row["case_label"] != entry["label"] or row["parameter"] != entry["parameter_path"].stem
                or int(row["year"]) != entry["year"] or month not in (6, 7, 8)
                or month in history[key]):
            raise ValueError(f"History manifest: inconsistent record for {key}")
        history[key].add(month)
    if any(history[key] != {6, 7, 8} for key in entries):
        raise ValueError("History manifest does not have all three summer months for each member")

    target = {}
    for row in read_rows(gpp_dir / "model_gpp_pft.csv"):
        key = (row["site"], int(row["instance"]))
        if key not in entries:
            raise ValueError(f"Model GPP: unexpected member {key}")
        entry = entries[key]
        if (row["case_label"] != entry["label"] or row["parameter"] != entry["parameter_path"].stem
                or int(row["model_year"]) != entry["year"]):
            raise ValueError(f"Model GPP: inconsistent record for {key}")
        if float(row["pft"]) != entry["pft"]:
            continue
        if key in target:
            raise ValueError(f"Model GPP: duplicate target PFT for {key}")
        fraction, gpp, total = (float(row[name]) for name in
                                ("site_area_fraction", "gpp_g_c_m2_day", "site_gpp_g_c_m2_day"))
        if (not all(math.isfinite(value) for value in (fraction, gpp, total))
                or not 0 < fraction <= 1):
            raise ValueError(f"Model GPP: invalid target area or GPP for {key}")
        target[key] = (fraction, gpp, total)
    missing = entries.keys() - target.keys()
    if missing:
        raise ValueError(f"Model GPP: missing target PFT for {sorted(missing)}")

    pixels = defaultdict(list)
    labels = {entry["site"]: entry["label"] for entry in entries.values()}
    pixel_sources = {}
    for row in read_rows(gpp_dir / "fluxcom_gpp_pixels.csv"):
        site = row["site"]
        if site not in labels or row["case_label"] != labels[site]:
            raise ValueError(f"FLUXCOM: unexpected site or label {site}")
        coverage = float(row["complete_fraction_of_footprint"])
        source = (row["source"], coverage)
        if site in pixel_sources and pixel_sources[site] != source:
            raise ValueError(f"FLUXCOM: inconsistent source or coverage for {site}")
        if not math.isfinite(coverage) or not 0 < coverage <= 1:
            raise ValueError(f"FLUXCOM: invalid coverage for {site}")
        pixel_sources[site] = source
        pixels[site].append((float(row["gpp_g_c_m2_day"]), float(row["overlap_area_m2"])))
    if labels.keys() - pixels.keys():
        raise ValueError(f"Missing FLUXCOM pixels for {sorted(labels.keys() - pixels.keys())}")

    wecann = {}
    for row in read_rows(gpp_dir / "wecann_gpp.csv"):
        site = row["site"]
        if site not in labels or row["case_label"] != labels[site] or site in wecann:
            raise ValueError(f"WECANN: unexpected or duplicate site {site}")
        value, coverage = float(row["gpp_g_c_m2_day"]), float(row["complete_fraction_of_footprint"])
        if (not math.isfinite(value) or not math.isfinite(coverage) or not 0 < coverage <= 1
                or row["summer_years"] != "2007-2015"):
            raise ValueError(f"WECANN: invalid GPP, coverage or period for {site}")
        wecann[site] = (value, coverage, row["source"])
    if labels.keys() - wecann.keys():
        raise ValueError(f"Missing WECANN data for {sorted(labels.keys() - wecann.keys())}")

    keys, sites = {}, defaultdict(list)
    for key, entry in sorted(entries.items()):
        parameter = entry["parameter_path"]
        key_path = parameter.parent / f"{parameter.stem.rsplit('_', 1)[0]}_key.csv"
        if key_path not in keys:
            keys[key_path] = read_key(key_path)
        quantiles = keys[key_path][parameter.stem]
        fraction, gpp, total = target[key]
        site = entry["site"]
        values, areas = np.asarray(pixels[site], dtype=float).T
        rmse, obs_mean, cutoff = upper_tail_rmse(values, areas, fraction, gpp)
        wecann_value, wecann_coverage, wecann_source = wecann[site]
        entry.update({"quantiles": quantiles, "fraction": fraction, "target_gpp": gpp,
                      "site_gpp": total, "fluxcom": rmse, "fluxcom_mean": obs_mean,
                      "fluxcom_cutoff": cutoff, "fluxcom_source": pixel_sources[site][0],
                      "fluxcom_coverage": pixel_sources[site][1], "wecann_value": wecann_value,
                      "wecann": abs(total - wecann_value), "wecann_coverage": wecann_coverage,
                      "wecann_source": wecann_source})
        sites[site].append(entry)
    return sites


def aggregate_pft_members(sites):
    """Average each member's site scores equally, requiring complete PFT coverage."""
    pft_sites = defaultdict(set)
    grouped = {}
    for site, site_members in sites.items():
        for member in site_members:
            pft = member["pft"]
            pft_sites[pft].add(site)
            parameter = member["parameter_path"].stem
            key = (pft, parameter)
            if key not in grouped:
                grouped[key] = {"pft": pft, "parameter": parameter,
                                "quantiles": member["quantiles"], "sites": {}}
            group = grouped[key]
            if site in group["sites"]:
                raise ValueError(f"{parameter}: duplicate member at {site}")
            if not np.array_equal(group["quantiles"], member["quantiles"]):
                raise ValueError(f"{parameter}: inconsistent parameter quantiles at {site}")
            group["sites"][site] = member

    by_pft = defaultdict(list)
    for (pft, parameter), member in sorted(grouped.items()):
        missing = pft_sites[pft] - member["sites"].keys()
        if missing:
            raise ValueError(f"{parameter}: missing sites {sorted(missing)}")
        for product in PRODUCTS:
            member[product] = math.fsum(m[product] for m in member["sites"].values()) / len(member["sites"])
        by_pft[pft].append(member)
    return dict(by_pft)


def plot_pft(pft, members, samples, output):
    fig, axes = plt.subplots(2, len(PARAMETERS), figsize=(17, 7.5), sharex="col", squeeze=False)
    member_x = factors(np.asarray([member["quantiles"] for member in members]))
    sample_x = factors(samples["quantiles"])
    for row, product in enumerate(PRODUCTS):
        y = np.asarray([member[product] for member in members])
        for col, parameter in enumerate(PARAMETERS):
            ax = axes[row, col]
            ax.scatter(sample_x[:, col], samples[product], s=5, color="0.6", alpha=0.35,
                       linewidths=0, label="GP predicted means")
            ax.scatter(member_x[:, col], y, s=40, color="#0072b2", edgecolor="k",
                       linewidths=0.5, zorder=5, label="Ensemble members")
            ax.axhline(0, color="0.3", linewidth=0.6)
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 1:
                ax.set_xlabel(f"{parameter} (× default)")
            if col == 0:
                ax.set_ylabel(f"Mean site {product.upper()} RMSE\n(g C m⁻² day⁻¹)")
        r2 = samples["r2"][product]
        text = f"{r2:.2f}" if r2 is not None else "undefined (constant scores)"
        axes[row, 0].text(0.02, 0.97, f"Fixed-kernel LOO R²: {text}",
                          transform=axes[row, 0].transAxes, va="top", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, markerscale=2)
    fig.suptitle(f"PFT {pft} ({len(members[0]['sites'])} sites): mean GPP RMSE vs parameters; "
                 f"{len(samples['quantiles'])} GP predictions", fontsize=15)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Restart plotter manifest")
    parser.add_argument("--gpp-dir", type=Path, required=True, help="GPP comparison output directory")
    parser.add_argument("--outdir", type=Path, required=True, help="New output directory")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()
    if args.outdir.exists():
        parser.error(f"Output directory already exists: {args.outdir}")
    if args.samples <= 0:
        parser.error("--samples must be positive")
    sites = load_inputs(args.manifest, args.gpp_dir)
    by_pft = aggregate_pft_members(sites)

    results = {}
    for pft, members in by_pft.items():
        x = np.asarray([member["quantiles"] for member in members])
        samples = {"quantiles": qmc.LatinHypercube(d=len(PARAMETERS), seed=args.seed).random(args.samples),
                   "r2": {}}
        for product in PRODUCTS:
            gp, r2 = fit_gp(x, np.asarray([member[product] for member in members]), args.seed)
            mean, sd = gp.predict(samples["quantiles"], return_std=True)
            samples[product], samples[f"{product}_sd"], samples["r2"][product] = mean, sd, r2
            negatives = int(np.count_nonzero(mean < 0))
            print(f"PFT {pft} {product}: {gp.kernel_}, fixed-kernel LOO R² {r2}, "
                  f"{negatives} negative GP predicted means", flush=True)
        results[pft] = samples

    args.outdir.mkdir(parents=True)
    with (args.outdir / "member_gpp_rmse.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("site", "case_label", "model_year", "instance", "parameter",
                         *(f"{name}_quantile" for name in PARAMETERS),
                         *(f"{name}_factor" for name in PARAMETERS),
                         "target_pft", "target_area_fraction", "target_gpp_g_c_m2_day",
                         "fluxcom_selected_mean_g_c_m2_day", "fluxcom_cutoff_g_c_m2_day",
                         "fluxcom_rmse_g_c_m2_day", "fluxcom_complete_fraction_of_footprint",
                         "fluxcom_source", "site_gpp_g_c_m2_day", "wecann_gpp_g_c_m2_day",
                         "wecann_rmse_g_c_m2_day", "wecann_complete_fraction_of_footprint",
                         "wecann_source"))
        for members in sites.values():
            for m in members:
                writer.writerow((m["site"], m["label"], m["year"], m["instance"],
                                 m["parameter_path"].stem, *m["quantiles"], *factors(m["quantiles"]),
                                 m["pft"], m["fraction"], m["target_gpp"], m["fluxcom_mean"],
                                 m["fluxcom_cutoff"], m["fluxcom"], m["fluxcom_coverage"],
                                 m["fluxcom_source"], m["site_gpp"], m["wecann_value"], m["wecann"],
                                 m["wecann_coverage"], m["wecann_source"]))
    with (args.outdir / "pft_member_gpp_rmse.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pft", "parameter", "site_count", "sites",
                         *(f"{name}_quantile" for name in PARAMETERS),
                         *(f"{name}_factor" for name in PARAMETERS),
                         "fluxcom_mean_site_rmse_g_c_m2_day",
                         "wecann_mean_site_rmse_g_c_m2_day"))
        for pft, members in by_pft.items():
            for m in members:
                writer.writerow((pft, m["parameter"], len(m["sites"]), ";".join(sorted(m["sites"])),
                                 *m["quantiles"], *factors(m["quantiles"]),
                                 m["fluxcom"], m["wecann"]))
    with (args.outdir / "emulator_gpp_samples.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pft", "site_count", "sample",
                         *(f"{name}_quantile" for name in PARAMETERS),
                         *(f"{name}_factor" for name in PARAMETERS),
                         "fluxcom_gp_mean", "fluxcom_gp_sd", "wecann_gp_mean", "wecann_gp_sd"))
        for pft, samples in results.items():
            for i, quantiles in enumerate(samples["quantiles"]):
                writer.writerow((pft, len(by_pft[pft][0]["sites"]), i, *quantiles, *factors(quantiles),
                                 samples["fluxcom"][i], samples["fluxcom_sd"][i],
                                 samples["wecann"][i], samples["wecann_sd"][i]))
    with (args.outdir / "emulator_diagnostics.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pft", "site_count", "product", "fixed_kernel_loo_r2", "negative_gp_means"))
        for pft, samples in results.items():
            for product in PRODUCTS:
                writer.writerow((pft, len(by_pft[pft][0]["sites"]), product,
                                 samples["r2"][product], np.count_nonzero(samples[product] < 0)))
    for pft, members in by_pft.items():
        plot_pft(pft, members, results[pft], args.outdir / f"gpp_rmse_PFT{pft}.png")
    print(f"Saved site and PFT GPP RMSE and emulator results to {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
