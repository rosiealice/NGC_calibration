#!/usr/bin/env python3
"""Plot provisional history-matching sensitivity and joint parameter projections."""

import argparse
import csv
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from round1_gpp_rmse_emulator import read_rows
from round1_rmse_emulator import PARAMETERS, factors


SCENARIOS = ((0.05, "05"), (0.10, "10"), (0.20, "20"))
LABELS = ("Vcmax25top", "Background mortality", "AGB allometry 1", "AGB allometry 2")
PAIRS = tuple(itertools.combinations(range(len(PARAMETERS)), 2))


def project_pair(x, y, implausibility, nroy, bins):
    """Return counts, survival fractions and minimum I for sampled 2D cells."""
    x, y, implausibility, nroy = (np.asarray(a) for a in (x, y, implausibility, nroy))
    if (x.ndim != 1 or x.size == 0 or y.shape != x.shape or implausibility.shape != x.shape
            or nroy.shape != x.shape or nroy.dtype != bool or not isinstance(bins, int) or bins < 1
            or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(implausibility).all()
            or np.any((x < 0) | (x > 1) | (y < 0) | (y > 1)) or np.any(implausibility < 0)):
        raise ValueError("Invalid candidate projection inputs")
    ix = np.minimum((x * bins).astype(int), bins - 1)
    iy = np.minimum((y * bins).astype(int), bins - 1)
    counts = np.zeros((bins, bins), dtype=int)
    survivors = np.zeros_like(counts)
    minima = np.full((bins, bins), np.inf)
    np.add.at(counts, (ix, iy), 1)
    np.add.at(survivors, (ix, iy), nroy.astype(int))
    np.minimum.at(minima, (ix, iy), implausibility)
    fractions = np.full(counts.shape, np.nan)
    np.divide(survivors, counts, out=fractions, where=counts > 0)
    minima[counts == 0] = np.nan
    return counts, survivors, fractions, minima


def load_inputs(summary_rows, candidate_rows, diagnostic_rows, site_rows):
    sites = {}
    for row in site_rows:
        site, label = row["site"], row["case_label"]
        if site in sites and sites[site] != label:
            raise ValueError(f"Inconsistent labels for {site}")
        sites[site] = label
    summary = {}
    for row in summary_rows:
        key = (int(row["pft"]), float(row["fraction"]))
        if key in summary:
            raise ValueError(f"Duplicate summary {key}")
        summary[key] = row
    pfts = sorted({key[0] for key in summary})
    if not pfts or set(summary) != {(pft, fraction) for pft in pfts for fraction, _ in SCENARIOS}:
        raise ValueError("Missing or unexpected scenario summaries")
    candidates = {pft: [] for pft in pfts}
    seen = set()
    for row in candidate_rows:
        pft, sample = int(row["pft"]), int(row["sample"])
        if pft not in candidates or (pft, sample) in seen:
            raise ValueError(f"Unexpected or duplicate candidate {pft}, {sample}")
        seen.add((pft, sample))
        quantiles = np.array([float(row[f"{name}_quantile"]) for name in PARAMETERS])
        values, mask = [], []
        for fraction, tag in SCENARIOS:
            threshold = float(summary[pft, fraction]["threshold"])
            value, flag = float(row[f"i_aggregate_{tag}"]), row[f"nroy_{tag}"]
            if flag not in ("True", "False") or not np.isfinite(value) or value < 0 or (flag == "True") != (value <= threshold):
                raise ValueError(f"Invalid candidate implausibility or mask {pft}, {sample}, {fraction}")
            values.append(value)
            mask.append(flag == "True")
        if not np.isfinite(quantiles).all() or np.any((quantiles < 0) | (quantiles > 1)):
            raise ValueError(f"Invalid candidate quantiles {pft}, {sample}")
        candidates[pft].append((sample, quantiles, values, mask))
    diagnostics = {pft: {} for pft in pfts}
    for row in diagnostic_rows:
        pft, fraction = int(row["pft"]), float(row["fraction"])
        key = (row["site"], row["variable"], int(row["quartile"]))
        if (pft not in diagnostics or (pft, fraction) not in summary or key[0] not in sites
                or key[1] not in ("height", "biomass", "gpp")
                or (key[1] == "gpp" and key[2] != 0)
                or (key[1] != "gpp" and key[2] not in range(1, 5))
                or (key, fraction) in diagnostics[pft]):
            raise ValueError(f"Unexpected or duplicate metric {pft}, {key}, {fraction}")
        value = float(row["fraction_violated"])
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid metric rejection fraction {pft}, {key}, {fraction}")
        diagnostics[pft][key, fraction] = value
    for pft in pfts:
        if not candidates[pft]:
            raise ValueError(f"PFT {pft}: no candidates")
        for k, (fraction, _) in enumerate(SCENARIOS):
            entry = summary[pft, fraction]
            count = sum(item[3][k] for item in candidates[pft])
            if (int(entry["n_candidates_prior"]) != len(candidates[pft]) or int(entry["n_nroy"]) != count
                    or not np.isclose(float(entry["fraction_of_prior"]), count / len(candidates[pft]))):
                raise ValueError(f"PFT {pft}, {fraction}: summary does not match candidates")
        metrics = {key for key, _ in diagnostics[pft]}
        if not metrics or set(diagnostics[pft]) != {(key, f) for key in metrics for f, _ in SCENARIOS}:
            raise ValueError(f"PFT {pft}: incomplete metric diagnostics")
    return pfts, summary, candidates, diagnostics, sites


def plot_survival(pfts, summary, output):
    fig, ax = plt.subplots(figsize=(8, 5))
    positions = np.arange(len(SCENARIOS))
    colors = ("#0072b2", "#d55e00", "#009e73", "#cc79a7")
    width = 0.7 / len(pfts)
    for i, pft in enumerate(pfts):
        x = positions + (i - (len(pfts) - 1) / 2) * width
        rows = [summary[pft, fraction] for fraction, _ in SCENARIOS]
        bars = ax.bar(x, [100 * float(row["fraction_of_prior"]) for row in rows], width,
                      label=f"PFT {pft}", color=colors[i % len(colors)])
        for bar, row in zip(bars, rows):
            ax.annotate(f'{row["n_nroy"]}/{row["n_candidates_prior"]}',
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(positions, [f"{fraction:.0%}" for fraction, _ in SCENARIOS])
    ax.set(xlabel="Assumed SD for each of observation error and discrepancy (% of observed mean)",
           ylabel="Sampled candidates surviving (%)", ylim=(0, 115))
    ax.set_title("Provisional NROY sensitivity")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.text(0.5, 0.01, "Exploratory GP-based screen; counts are samples, not proof of an empty region.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def make_projections(pft, samples, bins):
    quantiles = np.array([item[1] for item in samples])
    implausibility = np.array([item[2] for item in samples])
    mask = np.array([item[3] for item in samples], dtype=bool)
    edges = np.linspace(0, 1, bins + 1)
    factor_edges = factors(np.repeat(edges[:, None], len(PARAMETERS), axis=1))
    projections, rows = {}, []
    for k, (fraction, _) in enumerate(SCENARIOS):
        for i, j in PAIRS:
            counts, survivors, fractions, minima = project_pair(
                quantiles[:, i], quantiles[:, j], implausibility[:, k], mask[:, k], bins)
            projections[k, i, j] = counts, survivors, fractions, minima
            for a in range(bins):
                for b in range(bins):
                    rows.append((pft, fraction, PARAMETERS[i], PARAMETERS[j],
                                 factor_edges[a, i], factor_edges[a + 1, i],
                                 factor_edges[b, j], factor_edges[b + 1, j],
                                 counts[a, b], survivors[a, b],
                                 fractions[a, b] if counts[a, b] else "",
                                 minima[a, b] if counts[a, b] else ""))
    return projections, factor_edges, rows


def plot_projections(pft, samples, summary, projections, factor_edges, output, *, kind):
    if kind not in ("optical_depth", "minimum"):
        raise ValueError(f"Unknown projection kind {kind}")
    fig, axes = plt.subplots(len(SCENARIOS), len(PAIRS), figsize=(23, 10), squeeze=False)
    counts = [sum(item[3][k] for item in samples) for k in range(len(SCENARIOS))]
    thresholds = {float(summary[pft, fraction]["threshold"]) for fraction, _ in SCENARIOS}
    if len(thresholds) != 1:
        raise ValueError(f"PFT {pft}: projection scenarios have differing thresholds")
    threshold = thresholds.pop()
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError(f"PFT {pft}: invalid threshold")
    if kind == "minimum":
        maximum = max(float(np.max([item[2][k] for item in samples])) for k in range(len(SCENARIOS)))
        norm = TwoSlopeNorm(vmin=0, vcenter=threshold, vmax=max(maximum, threshold * 1.01))
        cmap = plt.get_cmap("RdYlBu_r").copy()
        color_label = f"Minimum aggregate implausibility (blue < {threshold:g}; yellow at {threshold:g}; warmer > {threshold:g})"
    else:
        norm = matplotlib.colors.Normalize(vmin=0, vmax=1)
        cmap = plt.get_cmap("viridis").copy()
        color_label = "Fraction of sampled candidates in cell that survive"
    cmap.set_bad("#d9d9d9")
    for k, (fraction, _) in enumerate(SCENARIOS):
        for col, (i, j) in enumerate(PAIRS):
            ax = axes[k, col]
            grid = projections[k, i, j][2 if kind == "optical_depth" else 3]
            image = ax.pcolormesh(factor_edges[:, i], factor_edges[:, j], np.ma.masked_invalid(grid.T),
                                  cmap=cmap, norm=norm, shading="flat", rasterized=True)
            ax.set_xlabel(f"{LABELS[i]} (× default)", fontsize=9)
            ax.set_ylabel(f"{LABELS[j]} (× default)", fontsize=9)
            ax.tick_params(labelsize=8)
            if col == 0:
                ax.text(-0.42, 0.5, f"{fraction:.0%} SD\n{counts[k]}/{len(samples)} survive",
                        transform=ax.transAxes, ha="center", va="center", fontsize=11, rotation=90)
    fig.suptitle(f"PFT {pft}: {'survival fraction' if kind == 'optical_depth' else 'minimum implausibility'} "
                 "in parameter-pair projections", fontsize=15)
    fig.subplots_adjust(left=0.065, right=0.92, bottom=0.10, top=0.92, wspace=0.55, hspace=0.45)
    colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.018, pad=0.02)
    colorbar.set_label(color_label)
    fig.text(0.5, 0.025, "Each cell projects over the other two parameters. Grey = no sampled candidates. "
             "Exploratory GP screen; projections are not independent parameter ranges.",
             ha="center", fontsize=10)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_constraints(pft, data, sites, output):
    order = {"height": 0, "biomass": 1, "gpp": 2}
    keys = sorted({key for key, _ in data}, key=lambda key: (sites[key[0]], order[key[1]], key[2]))
    values = np.array([[data[key, fraction] for fraction, _ in SCENARIOS] for key in keys])
    labels = [f"{sites[site]} - {variable.upper()}" + (f" Q{q}" if q else "")
              for site, variable, q in keys]
    fig, ax = plt.subplots(figsize=(7, max(5, len(keys) * 0.29 + 2.4)))
    image = ax.imshow(values, aspect="auto", cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(len(SCENARIOS)), [f"{fraction:.0%}" for fraction, _ in SCENARIOS])
    ax.set_yticks(range(len(keys)), labels, fontsize=8)
    ax.set_xlabel("Assumed SD for each of observation error and discrepancy")
    ax.set_title(f"PFT {pft}: fraction rejected by each metric")
    for i in range(len(keys)):
        for j in range(len(SCENARIOS)):
            ax.text(j, i, f"{values[i, j]:.0%}", ha="center", va="center",
                    fontsize=8, color="white" if values[i, j] < 0.55 else "black")
    for i in range(1, len(keys)):
        if keys[i][0] != keys[i - 1][0]:
            ax.axhline(i - 0.5, color="white", linewidth=1)
    fig.colorbar(image, ax=ax, label="Fraction of sampled candidates violating metric")
    fig.text(0.5, 0.01, "Metrics can reject the same candidates; rows must not be summed.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True, help="Quartile observations with site labels")
    parser.add_argument("--outdir", type=Path, required=True, help="New output directory")
    parser.add_argument("--bins", type=int, default=8, help="Bins per projected parameter axis")
    args = parser.parse_args()
    if args.outdir.exists() or args.bins < 1:
        parser.error("Output directory must not exist and bins must be positive")
    pfts, summary, candidates, diagnostics, sites = load_inputs(
        read_rows(args.results / "summary.csv"), read_rows(args.results / "candidate_screening.csv"),
        read_rows(args.results / "metric_diagnostics.csv"), read_rows(args.observations))
    projections = {pft: make_projections(pft, candidates[pft], args.bins) for pft in pfts}
    args.outdir.mkdir(parents=True)
    with (args.outdir / "parameter_projection_cells.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pft", "fraction", "parameter_x", "parameter_y", "x_factor_low", "x_factor_high",
                         "y_factor_low", "y_factor_high", "candidate_count", "nroy_count",
                         "nroy_fraction", "minimum_implausibility"))
        for pft in pfts:
            writer.writerows(projections[pft][2])
    plot_survival(pfts, summary, args.outdir / "scenario_survival.png")
    for pft in pfts:
        grids, edges, _ = projections[pft]
        for kind in ("optical_depth", "minimum"):
            plot_projections(pft, candidates[pft], summary, grids, edges,
                             args.outdir / f"parameter_{kind}_PFT{pft}.png", kind=kind)
        plot_constraints(pft, diagnostics[pft], sites, args.outdir / f"metric_rejection_PFT{pft}.png")
    print(f"Saved scenario plots and projection data to {args.outdir}")


if __name__ == "__main__":
    main()
