#!/usr/bin/env python3
"""Combine normalized height, biomass and FLUXCOM errors and emulate fitness by PFT."""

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

from plot_round1_lai_distributions import latest_summer
from round1_gpp_rmse_emulator import fit_gp, read_rows
from round1_rmse_emulator import PARAMETERS, factors


VARIABLES = ("height", "biomass", "gpp")


def combine_scores(manifest, product_rows, member_rows, gpp_rows):
    """Match scores by PFT, parameter and site; average products, sites and variables."""
    expected = {}
    member_sites = defaultdict(set)
    for row in manifest:
        site, parameter = row["site"], Path(row["parameter_file"]).stem
        match = re.fullmatch(r"PFT(\d+)_f09_\d+", site)
        if not match:
            raise ValueError(f"Invalid manifest site: {site}")
        pft = int(match[1])
        key = (pft, parameter, site)
        if key in expected:
            raise ValueError(f"Duplicate manifest member/site: {key}")
        expected[key] = row
        member_sites[pft, parameter].add(site)
    if not expected:
        raise ValueError("Empty manifest")
    pft_sites = defaultdict(set)
    for pft, parameter, site in expected:
        pft_sites[pft].add(site)
    for (pft, parameter), sites in member_sites.items():
        if sites != pft_sites[pft]:
            raise ValueError(f"{parameter}: incomplete PFT site coverage")

    members = {}
    for row in member_rows:
        key = (int(row["pft"]), row["member"])
        if key in members:
            raise ValueError(f"Duplicate height/biomass member: {key}")
        quantiles = np.array([float(row[f"{name}_quantile"]) for name in PARAMETERS])
        if not np.isfinite(quantiles).all() or np.any((quantiles < 0) | (quantiles > 1)):
            raise ValueError(f"Invalid parameter quantiles: {key}")
        members[key] = {"pft": key[0], "parameter": key[1], "quantiles": quantiles}
    if members.keys() != member_sites.keys():
        raise ValueError("Height/biomass members do not match manifest")

    products = defaultdict(dict)
    for row in product_rows:
        key = (int(row["pft"]), row["member"], row["site"])
        if key not in expected or row["case_label"] != expected[key]["case_label"]:
            raise ValueError(f"Unexpected height/biomass member/site: {key}")
        variable, product = row["variable"], row["product"]
        if variable not in VARIABLES[:2] or not product or (variable, product) in products[key]:
            raise ValueError(f"Invalid or duplicate product for {key}: {variable}, {product}")
        rmse, mean = float(row["rmse"]), float(row["observed_mean"])
        if not math.isfinite(rmse) or rmse < 0 or not math.isfinite(mean) or mean <= 0:
            raise ValueError(f"Invalid RMSE or observed mean for {key}: {product}")
        products[key][variable, product] = rmse / mean
    if products.keys() != expected.keys():
        raise ValueError("Height/biomass site scores do not match manifest")

    site_products = defaultdict(set)
    for (pft, parameter, site), values in products.items():
        site_products[pft, site].update(values)
    for key, values in products.items():
        if set(values) != site_products[key[0], key[2]]:
            raise ValueError(f"Inconsistent products across members at {key[2]}")
        if any(not any(kind == variable for kind, _ in values) for variable in VARIABLES[:2]):
            raise ValueError(f"Missing height or biomass products for {key}")

    gpp = {}
    for row in gpp_rows:
        key = (int(row["target_pft"]), row["parameter"], row["site"])
        if key not in expected or key in gpp:
            raise ValueError(f"Unexpected or duplicate GPP member/site: {key}")
        entry = expected[key]
        if (row["case_label"] != entry["case_label"]
                or int(row["instance"]) != int(entry["instance"])
                or int(row["model_year"]) != latest_summer(entry["restart_date"])):
            raise ValueError(f"GPP score does not match manifest: {key}")
        quantiles = np.array([float(row[f"{name}_quantile"]) for name in PARAMETERS])
        if not np.array_equal(quantiles, members[key[:2]]["quantiles"]):
            raise ValueError(f"Parameter quantiles do not match for {key}")
        rmse, mean = float(row["fluxcom_rmse_g_c_m2_day"]), float(row["fluxcom_selected_mean_g_c_m2_day"])
        if not math.isfinite(rmse) or rmse < 0 or not math.isfinite(mean) or mean <= 0:
            raise ValueError(f"Invalid FLUXCOM RMSE or selected mean for {key}")
        gpp[key] = rmse / mean
    if gpp.keys() != expected.keys():
        raise ValueError("GPP site scores do not match manifest")

    site_scores = []
    for key in sorted(expected):
        scores = {variable: math.fsum(score for (kind, _), score in products[key].items()
                                     if kind == variable)
                            / sum(kind == variable for kind, _ in products[key])
                  for variable in VARIABLES[:2]}
        scores["gpp"] = gpp[key]
        scores["combined"] = math.fsum(scores[v] for v in VARIABLES) / len(VARIABLES)
        site_scores.append({"pft": key[0], "parameter": key[1], "site": key[2], **scores})
    for key, member in members.items():
        rows = [row for row in site_scores if (row["pft"], row["parameter"]) == key]
        member["sites"] = sorted(row["site"] for row in rows)
        for variable in (*VARIABLES, "combined"):
            member[variable] = math.fsum(row[variable] for row in rows) / len(rows)
    return site_scores, members


def plot_pft(pft, members, samples, r2, output):
    fig, axes = plt.subplots(1, len(PARAMETERS), figsize=(17, 4.5), sharey=True)
    member_x = factors(np.asarray([m["quantiles"] for m in members]))
    sample_x = factors(samples["quantiles"])
    for col, (ax, parameter) in enumerate(zip(axes, PARAMETERS)):
        ax.scatter(sample_x[:, col], samples["mean"], s=5, color="0.6", alpha=0.35,
                   linewidths=0, label="GP predicted means")
        ax.scatter(member_x[:, col], [m["combined"] for m in members], s=40,
                   color="#0072b2", edgecolor="k", linewidths=0.5, zorder=5,
                   label="Ensemble members")
        ax.set_xlabel(f"{parameter} (× default)")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Combined normalized RMSE")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, markerscale=2)
    r2_text = f"{r2:.2f}" if r2 is not None else "undefined"
    fig.suptitle(f"PFT {pft} ({len(members[0]['sites'])} sites): combined fitness; "
                 f"{len(samples['quantiles'])} GP predictions; fixed-kernel LOO R² {r2_text}")
    fig.tight_layout(rect=(0, 0.09, 1, 0.93))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--rmse-dir", type=Path, required=True, help="Height/biomass RMSE output directory")
    parser.add_argument("--gpp-dir", type=Path, required=True, help="GPP RMSE output directory")
    parser.add_argument("--outdir", type=Path, required=True, help="New output directory")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()
    if args.outdir.exists():
        parser.error(f"Output directory already exists: {args.outdir}")
    if args.samples <= 0:
        parser.error("--samples must be positive")

    site_scores, members = combine_scores(
        read_rows(args.manifest), read_rows(args.rmse_dir / "site_product_rmse.csv"),
        read_rows(args.rmse_dir / "member_rmse.csv"), read_rows(args.gpp_dir / "member_gpp_rmse.csv"))
    by_pft = defaultdict(list)
    for (pft, _), member in sorted(members.items()):
        by_pft[pft].append(member)

    results = {}
    for pft, group in by_pft.items():
        x = np.asarray([m["quantiles"] for m in group])
        gp, r2 = fit_gp(x, [m["combined"] for m in group], args.seed)
        quantiles = qmc.LatinHypercube(d=len(PARAMETERS), seed=args.seed).random(args.samples)
        mean, sd = gp.predict(quantiles, return_std=True)
        results[pft] = {"quantiles": quantiles, "mean": mean, "sd": sd, "r2": r2}
        print(f"PFT {pft}: {gp.kernel_}, fixed-kernel LOO R² {r2}, "
              f"{np.count_nonzero(mean < 0)} negative GP predicted means", flush=True)

    args.outdir.mkdir(parents=True)
    score_columns = (*(f"{v}_normalized_rmse" for v in VARIABLES), "combined_fitness")
    with (args.outdir / "site_fitness.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pft", "parameter", "site", *score_columns))
        for row in site_scores:
            writer.writerow((row["pft"], row["parameter"], row["site"],
                             *(row[v] for v in (*VARIABLES, "combined"))))
    with (args.outdir / "member_fitness.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pft", "parameter", "site_count", "sites",
                         *(f"{name}_quantile" for name in PARAMETERS),
                         *(f"{name}_factor" for name in PARAMETERS), *score_columns))
        for (_, parameter), member in sorted(members.items()):
            writer.writerow((member["pft"], parameter, len(member["sites"]), ";".join(member["sites"]),
                             *member["quantiles"], *factors(member["quantiles"]),
                             *(member[v] for v in (*VARIABLES, "combined"))))
    with (args.outdir / "emulator_samples.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pft", "sample", *(f"{name}_quantile" for name in PARAMETERS),
                         *(f"{name}_factor" for name in PARAMETERS), "gp_mean", "gp_sd"))
        for pft, result in results.items():
            for i, quantiles in enumerate(result["quantiles"]):
                writer.writerow((pft, i, *quantiles, *factors(quantiles), result["mean"][i], result["sd"][i]))
    with (args.outdir / "emulator_diagnostics.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pft", "site_count", "fixed_kernel_loo_r2", "negative_gp_means"))
        for pft, result in results.items():
            writer.writerow((pft, len(by_pft[pft][0]["sites"]), result["r2"],
                             np.count_nonzero(result["mean"] < 0)))
            plot_pft(pft, by_pft[pft], result, result["r2"], args.outdir / f"fitness_PFT{pft}.png")
    print(f"Saved combined fitness results to {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
