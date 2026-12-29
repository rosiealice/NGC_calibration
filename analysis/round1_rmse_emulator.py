#!/usr/bin/env python3
"""Score round-one members against observed distributions and emulate the error surface.

Recomputes the model and observed curves drawn by plot_round1_restart_distributions.py
from its restart manifest, computes per-member RMSEs, fits a Gaussian-process emulator
per PFT ensemble and resamples it.
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from plot_round1_restart_distributions import ROOT, load_observations, member_curves

sys.path.insert(0, str(ROOT / "params"))
from generate_round1 import BOUNDS  # noqa: E402

PARAMETERS = tuple(BOUNDS)
METRICS = (
    ("height", "Height RMSE (m)"),
    ("biomass", "Biomass RMSE (kg C m$^{-2}$)"),
    ("aggregate", "Aggregate normalized RMSE"),
)
GRID = (np.arange(1000) + 0.5) / 1000


def step_values(curve, x=GRID):
    """Evaluate a model curve drawn with step(where="post")."""
    edges, values = curve
    return values[np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(values) - 1)]


def line_values(curve, x=GRID):
    """Evaluate an observed curve drawn as a piecewise-linear line."""
    return np.interp(x, *curve)


def curve_errors(model_curve, observations):
    """Return (product, RMSE, observed mean) for each observation with coverage."""
    model = step_values(model_curve)
    results = []
    for name, _, _, curve, _ in observations:
        if curve is None:
            continue
        observed = line_values(curve)
        results.append((name, float(np.sqrt(np.mean((model - observed) ** 2))),
                        float(observed.mean())))
    return results


def member_scores(errors):
    """Combine per-site errors of one member into its height, biomass and aggregate scores.

    Biomass products are weighted equally within each site. Each site is weighted equally.
    The aggregate averages height and biomass RMSEs, each normalized by the observed mean.
    """
    scores = {kind: [] for kind in ("height", "biomass", "nheight", "nbiomass")}
    for site_errors in errors:
        for kind in ("height", "biomass"):
            items = site_errors[kind]
            if not items:
                raise ValueError(f"No observed {kind} distribution for a site")
            scores[kind].append(np.mean([rmse for _, rmse, _ in items]))
            scores[f"n{kind}"].append(np.mean([rmse / mean for _, rmse, mean in items]))
    height, biomass = np.mean(scores["height"]), np.mean(scores["biomass"])
    aggregate = (np.mean(scores["nheight"]) + np.mean(scores["nbiomass"])) / 2
    return {"height": height, "biomass": biomass, "aggregate": aggregate}


def read_key(path):
    with path.open(newline="") as stream:
        return {row["ensemble"]: np.array([float(row[name]) for name in PARAMETERS])
                for row in csv.DictReader(stream)}


def factors(quantiles):
    bounds = np.array([BOUNDS[name] for name in PARAMETERS])
    return 1 + bounds * (2 * np.asarray(quantiles) - 1)


def fit_emulator(x, y, seed):
    """Fit a GP to log(error) on parameter quantiles, with leave-one-out skill."""
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * RBF(np.full(x.shape[1], 0.5), (0.05, 100.0))
              + WhiteKernel(1e-2, (1e-6, 1.0)))
    target = np.log(y)
    gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=20,
                                  random_state=seed).fit(x, target)
    loo = np.empty_like(target)
    for i in range(len(target)):
        keep = np.arange(len(target)) != i
        fixed = GaussianProcessRegressor(gp.kernel_, normalize_y=True, optimizer=None)
        loo[i] = fixed.fit(x[keep], target[keep]).predict(x[i:i + 1])[0]
    r2 = 1 - np.sum((loo - target) ** 2) / np.sum((target - target.mean()) ** 2)
    return gp, float(r2)


def plot(pft, members, samples, best, output):
    fig, axes = plt.subplots(len(METRICS), len(PARAMETERS), figsize=(16, 11),
                             sharex="col", sharey="row", squeeze=False)
    member_x = factors(np.array([member["quantiles"] for member in members]))
    sample_x = factors(samples["quantiles"])
    for row, (metric, label) in enumerate(METRICS):
        y = np.array([member[metric] for member in members])
        for col, name in enumerate(PARAMETERS):
            ax = axes[row, col]
            ax.scatter(sample_x[:, col], samples[metric], s=4, color="0.6", alpha=0.35,
                       linewidths=0, label="Emulator samples")
            ax.scatter(sample_x[best, col], samples[metric][best], s=5, color="#e69f00",
                       alpha=0.6, linewidths=0, label="Best 10% aggregate (emulated)")
            ax.scatter(member_x[:, col], y, s=40, color="#0072b2", edgecolor="k",
                       linewidths=0.5, zorder=5, label="Ensemble members")
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            if row == len(METRICS) - 1:
                ax.set_xlabel(f"{name} (× default)")
            if col == 0:
                ax.set_ylabel(label)
        axes[row, 0].text(0.02, 0.97, f"GP LOO R² = {samples['r2'][metric]:.2f}",
                          transform=axes[row, 0].transAxes, va="top", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, markerscale=3)
    fig.suptitle(f"Round 1 PFT {pft}: member error vs parameters, with "
                 f"{len(samples['quantiles'])} GP emulator samples", fontsize=15)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="restart_manifest.csv written by plot_round1_restart_distributions.py")
    parser.add_argument("--outdir", type=Path, required=True, help="New output directory")
    parser.add_argument("--benchmarks", type=Path, default=ROOT / "benchmarks")
    parser.add_argument("--samples", type=int, default=2000, help="Emulator resamples per PFT")
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()
    if args.outdir.exists():
        parser.error(f"Output directory already exists: {args.outdir}")
    with args.manifest.open(newline="") as stream:
        entries = list(csv.DictReader(stream))
    if not entries:
        parser.error(f"{args.manifest}: empty manifest")
    sites = list(dict.fromkeys(entry["site"] for entry in entries))
    observations = load_observations(args.benchmarks, sites)

    rows, members = [], {}
    for entry in entries:
        site, param = entry["site"], Path(entry["parameter_file"])
        pft = int(site.split("_")[0][3:])
        height, biomass = member_curves(Path(entry["restart_file"]), param)
        errors = {"height": curve_errors(height, observations[site]["height"]),
                  "biomass": curve_errors(biomass, observations[site]["biomass"])}
        key = (pft, param.stem)
        if key not in members:
            quantiles = read_key(param.parent / f"{param.stem.rsplit('_', 1)[0]}_key.csv")[param.stem]
            members[key] = {"pft": pft, "member": param.stem, "quantiles": quantiles,
                            "errors": {}}
        if site in members[key]["errors"]:
            raise ValueError(f"{args.manifest}: duplicate {param.stem} at {site}")
        members[key]["errors"][site] = errors
        for kind, items in errors.items():
            for product, rmse, mean in items:
                rows.append((pft, site, entry["case_label"], param.stem, kind, product,
                             rmse, mean, rmse / mean))
        print(f"{site} {param.stem}: height {errors['height'][0][1]:.2f} m", flush=True)

    by_pft = {}
    for (pft, _), member in sorted(members.items()):
        pft_sites = sorted({s for s in sites if s.startswith(f"PFT{pft}_")})
        if sorted(member["errors"]) != pft_sites:
            raise ValueError(f"{member['member']}: missing sites {set(pft_sites) - set(member['errors'])}")
        member.update(member_scores([member["errors"][s] for s in pft_sites]))
        by_pft.setdefault(pft, []).append(member)

    args.outdir.mkdir(parents=True)
    with (args.outdir / "site_product_rmse.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pft", "site", "case_label", "member", "variable", "product",
                         "rmse", "observed_mean", "normalized_rmse"))
        writer.writerows(rows)
    with (args.outdir / "member_rmse.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pft", "member", *(f"{p}_quantile" for p in PARAMETERS),
                         *(f"{p}_factor" for p in PARAMETERS),
                         *(metric for metric, _ in METRICS)))
        for pft, group in by_pft.items():
            for m in group:
                writer.writerow((pft, m["member"], *m["quantiles"], *factors(m["quantiles"]),
                                 *(m[metric] for metric, _ in METRICS)))

    sampler = qmc.LatinHypercube(d=len(PARAMETERS), seed=args.seed)
    with (args.outdir / "emulator_samples.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pft", "sample", *(f"{p}_quantile" for p in PARAMETERS),
                         *(f"{p}_factor" for p in PARAMETERS),
                         *(f"{metric}{suffix}" for metric, _ in METRICS
                           for suffix in ("", "_log_sd"))))
        for pft, group in by_pft.items():
            x = np.array([m["quantiles"] for m in group])
            samples = {"quantiles": sampler.random(args.samples), "r2": {}}
            for metric, _ in METRICS:
                gp, r2 = fit_emulator(x, np.array([m[metric] for m in group]), args.seed)
                mean, sd = gp.predict(samples["quantiles"], return_std=True)
                samples[metric], samples[f"{metric}_log_sd"] = np.exp(mean), sd
                samples["r2"][metric] = r2
                print(f"PFT {pft} {metric}: {gp.kernel_}, LOO R² {r2:.2f}", flush=True)
            best = samples["aggregate"] <= np.quantile(samples["aggregate"], 0.1)
            for i, q in enumerate(samples["quantiles"]):
                writer.writerow((pft, i, *q, *factors(q),
                                 *(samples[f"{metric}{suffix}"][i] for metric, _ in METRICS
                                   for suffix in ("", "_log_sd"))))
            plot(pft, group, samples, best, args.outdir / f"rmse_vs_parameters_pft{pft}.png")
    print(f"Saved RMSE tables, emulator samples and plots to {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
