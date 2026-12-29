#!/usr/bin/env python3
"""Explore provisional history-matching sensitivity, without selecting members."""

import argparse
import csv
import math
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor

from history_matching import univariate_implausibility, wave_diagnostics
from round1_gpp_rmse_emulator import fit_gp, read_rows
from round1_rmse_emulator import PARAMETERS, factors


def load_data(model_rows, tolerance_rows, gpp_rows):
    observations, samples, parameters = {}, defaultdict(dict), defaultdict(dict)
    for row in tolerance_rows:
        key = (int(row["pft"]), row["site"], row["variable"], int(row["quartile"]))
        if key in observations or key[2] not in ("height", "biomass") or not 1 <= key[3] <= 4:
            raise ValueError(f"Invalid or duplicate observation {key}")
        observations[key] = tuple(float(row[name]) for name in ("mean", "tolerance_lower", "tolerance_upper"))
    for row in model_rows:
        key = (int(row["pft"]), row["site"], row["variable"], int(row["quartile"]))
        name = row["parameter"]
        if key not in observations or name in samples[key]:
            raise ValueError(f"Unexpected or duplicate model quartile {key}, {name}")
        x = np.array([float(row[f"{p}_quantile"]) for p in PARAMETERS])
        if (not np.isfinite(x).all() or np.any((x < 0) | (x > 1))
                or (name in parameters[key[0]] and not np.array_equal(parameters[key[0]][name], x))):
            raise ValueError(f"Invalid or inconsistent parameters {key}, {name}")
        parameters[key[0]][name] = x
        samples[key][name] = float(row["mean"])
    fractions = defaultdict(set)
    for row in gpp_rows:
        site, name = row["site"], row["parameter"]
        pft = int(site.split("_")[0].removeprefix("PFT"))
        key = (pft, site, "gpp", 0)
        if name not in parameters[pft] or name in samples[key]:
            raise ValueError(f"Unexpected or duplicate GPP member {key}, {name}")
        obs = tuple(float(row[field]) for field in ("fluxcom_mean", "tolerance_lower", "tolerance_upper"))
        if key in observations and not np.allclose(observations[key], obs, rtol=1e-12, atol=1e-12):
            raise ValueError(f"GPP observation target changes across members: {key}")
        observations[key] = obs
        fractions[key].add(float(row["target_area_fraction"]))
        samples[key][name] = float(row["model_gpp"])
    if not observations or set(observations) != set(samples):
        raise ValueError("Observation and model metrics do not match")
    for pft, site in {(key[0], key[1]) for key in observations}:
        expected = {(pft, site, variable, q) for variable in ("height", "biomass") for q in range(1, 5)}
        expected.add((pft, site, "gpp", 0))
        if not expected.issubset(observations):
            raise ValueError(f"Incomplete height, biomass or GPP targets for {site}")
    for key in observations:
        if set(samples[key]) != set(parameters[key[0]]):
            raise ValueError(f"Incomplete members for {key}")
        if key[2] == "gpp" and len(fractions[key]) != 1:
            raise ValueError(f"GPP retained fraction varies across members: {key}")
        if key[2] != "gpp" and any((key[0], key[1], key[2], q) not in observations for q in range(1, 5)):
            raise ValueError(f"Missing observation quartiles for {key}")
        if not np.isfinite(observations[key]).all() or not np.isfinite(list(samples[key].values())).all():
            raise ValueError(f"Nonfinite observation or model output: {key}")
    return observations, samples, parameters


def fit_output_gp(x, y, seed):
    gp, r2 = fit_gp(x, y, seed)
    loo_mean, loo_sd = np.empty(len(y)), np.empty(len(y))
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        loo = GaussianProcessRegressor(gp.kernel_, normalize_y=True, optimizer=None)
        loo.fit(x[keep], y[keep])
        mean, sd = loo.predict(x[i:i + 1], return_std=True)
        loo_mean[i], loo_sd[i] = mean[0], sd[0]
    if np.any(loo_sd <= 0):
        raise ValueError("GP leave-one-out predictive SD must be positive")
    errors = y - loo_mean
    return gp, r2, float(np.sqrt(np.mean(errors ** 2))), float(np.mean(np.abs(errors) <= 1.96 * loo_sd))


def write_rows(path, header, rows):
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quartile-dir", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--threshold", type=float, default=3.0)
    parser.add_argument("--method", choices=("max", "order_stat"), default="max")
    parser.add_argument("--order-stat-k", type=int, default=1)
    args = parser.parse_args()
    if args.outdir.exists() or args.samples <= 0 or not math.isfinite(args.threshold) or args.threshold <= 0:
        parser.error("Output must not exist; samples and threshold must be positive")
    folder = args.quartile_dir
    observations, training, parameters = load_data(
        read_rows(folder / "model_quartiles.csv"), read_rows(folder / "quartile_spatial_tolerances.csv"),
        read_rows(folder / "fluxcom_gpp_spatial_tolerances.csv"))
    candidate_rows, metric_rows, validation_rows, summary_rows = [], [], [], []
    predictions = []
    for pft in sorted(parameters):
        names = sorted(parameters[pft])
        x = np.array([parameters[pft][name] for name in names])
        if len(np.unique(x, axis=0)) != len(x):
            raise ValueError(f"PFT {pft}: duplicate parameter designs")
        theta = qmc.LatinHypercube(d=len(PARAMETERS), seed=args.seed).random(args.samples)
        keys = sorted(key for key in observations if key[0] == pft)
        obs = np.array([observations[key][0] for key in keys])
        lower = np.array([observations[key][1] for key in keys])
        upper = np.array([observations[key][2] for key in keys])
        scales = np.array([
            (observations[key][0] if key[2] == "gpp" else
             np.mean([observations[(pft, key[1], key[2], q)][0] for q in range(1, 5)]))
            for key in keys
        ])
        if not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError(f"PFT {pft}: observed site-variable means must be positive")
        means, variances = np.empty((args.samples, len(keys))), np.empty((args.samples, len(keys)))
        for j, key in enumerate(keys):
            y = np.array([training[key][name] for name in names])
            gp, r2, loo_rmse, coverage = fit_output_gp(x, y, args.seed)
            means[:, j], sd = gp.predict(theta, return_std=True)
            variances[:, j] = sd ** 2
            validation_rows.append((*key, len(names), r2, loo_rmse, coverage, str(gp.kernel_)))
            print(f"PFT {pft}: fitted {j + 1}/{len(keys)} {key[1:]} LOO coverage={coverage:.3f}", flush=True)
        scenario_results = {}
        for fraction in (0.05, 0.10, 0.20):
            var_obs = (fraction * scales) ** 2
            var_disc = (fraction * scales) ** 2
            implausibility, signed = univariate_implausibility(
                obs=obs, var_obs=var_obs, var_disc=var_disc, emu_mean=means, var_emu=variances,
                lower=lower, upper=upper)
            diag = wave_diagnostics(implausibility, threshold=args.threshold, theta=theta,
                                    prior_mask=np.ones(args.samples, dtype=bool), var_obs=var_obs,
                                    var_disc=var_disc, var_emu=variances, method=args.method,
                                    order_stat_k=args.order_stat_k)
            if diag["empty"]:
                warnings.warn(f"PFT {pft}, fraction {fraction}: empty provisional NROY; "
                              "check discrepancy, observations, threshold and model bias", stacklevel=1)
            scenario_results[fraction] = (implausibility, signed, diag)
            summary_rows.append((pft, fraction, args.method, args.order_stat_k, args.threshold,
                                 diag["n_candidates_prior"], diag["n_nroy"], diag["nroy_fraction_of_prior"],
                                 diag["nroy_fraction_of_prev_wave"], diag["min_implausibility"],
                                 diag["closest_index"], *diag["closest_theta"], diag["empty"], args.seed))
            for j, key in enumerate(keys):
                ratios = diag["ratio_quantiles"][:, j] if diag["ratio_quantiles"] is not None else ("", "", "")
                metric_rows.append((*key, fraction, obs[j], scales[j], var_obs[j], var_disc[j],
                                    diag["violated_fraction"][j], diag["unique_fraction"][j], *ratios))
            print(f"PFT {pft} scenario {fraction:.0%}: {diag['n_nroy']}/{args.samples} survive", flush=True)
        for i in range(args.samples):
            candidate_rows.append((pft, i, *theta[i], *factors(theta[i]),
                                   *(value for fraction in (0.05, 0.10, 0.20)
                                     for value in (scenario_results[fraction][2]["aggregate"][i],
                                                   scenario_results[fraction][2]["mask"][i]))))
            for j, key in enumerate(keys):
                predictions.append((pft, i, *key[1:], obs[j], lower[j], upper[j], means[i, j], variances[i, j],
                                    *(value for fraction in (0.05, 0.10, 0.20)
                                      for value in (scenario_results[fraction][0][i, j],
                                                    scenario_results[fraction][1][i, j],
                                                    scenario_results[fraction][2]["ratio"][i, j]))))
    args.outdir.mkdir(parents=True)
    write_rows(args.outdir / "summary.csv",
               ("pft", "fraction", "method", "order_stat_k", "threshold", "n_candidates_prior", "n_nroy",
                "fraction_of_prior", "fraction_of_previous_wave", "min_implausibility", "closest_sample",
                *(f"closest_{p}_quantile" for p in PARAMETERS), "empty", "seed"), summary_rows)
    write_rows(args.outdir / "metric_diagnostics.csv",
               ("pft", "site", "variable", "quartile", "fraction", "observation", "site_variable_mean",
                "var_obs", "var_disc", "fraction_violated", "fraction_uniquely_violated",
                "var_ratio_p50", "var_ratio_p75", "var_ratio_p95"), metric_rows)
    write_rows(args.outdir / "emulator_validation.csv",
               ("pft", "site", "variable", "quartile", "n_train", "fixed_kernel_loo_r2", "fixed_kernel_loo_rmse",
                "fixed_kernel_loo_95pct_coverage", "kernel"), validation_rows)
    write_rows(args.outdir / "candidate_screening.csv",
               ("pft", "sample", *(f"{p}_quantile" for p in PARAMETERS), *(f"{p}_factor" for p in PARAMETERS),
                *(field for tag in ("05", "10", "20") for field in (f"i_aggregate_{tag}", f"nroy_{tag}"))), candidate_rows)
    write_rows(args.outdir / "metric_predictions.csv",
               ("pft", "sample", "site", "variable", "quartile", "obs", "lower", "upper", "emu_mean", "var_emu",
                *(field for tag in ("05", "10", "20")
                  for field in (f"implausibility_{tag}", f"signed_residual_{tag}", f"var_ratio_{tag}"))), predictions)
    print(f"Saved provisional sensitivity analysis to {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
