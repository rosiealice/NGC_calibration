#!/usr/bin/env python3
"""Calculate the retained FLUXCOM upper-tail mean and spatial tolerance."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from round1_gpp_rmse_emulator import read_rows, upper_tail_rmse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pixels", type=Path, required=True)
    parser.add_argument("--members", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    pixels = defaultdict(list)
    for row in read_rows(args.pixels):
        pixels[row["site"]].append((float(row["gpp_g_c_m2_day"]), float(row["overlap_area_m2"])))
    output = []
    for row in read_rows(args.members):
        site = row["site"]
        if site not in pixels:
            raise ValueError(f"{site}: no FLUXCOM pixels")
        values, areas = zip(*pixels[site])
        fraction = float(row["target_area_fraction"])
        model = float(row["target_gpp_g_c_m2_day"])
        rmse, mean, cutoff = upper_tail_rmse(values, areas, fraction, model)
        spatial_sd, _, _ = upper_tail_rmse(values, areas, fraction, mean)
        if not (math.isclose(mean, float(row["fluxcom_selected_mean_g_c_m2_day"]), rel_tol=1e-10, abs_tol=1e-12)
                and math.isclose(rmse, float(row["fluxcom_rmse_g_c_m2_day"]), rel_tol=1e-10, abs_tol=1e-12)
                and math.isclose(cutoff, float(row["fluxcom_cutoff_g_c_m2_day"]), rel_tol=1e-10, abs_tol=1e-12)):
            raise ValueError(f"{site} {row['parameter']}: existing GPP score mismatch")
        output.append((site, row["case_label"], row["instance"], row["parameter"], fraction,
                       model, mean, spatial_sd, mean - 3 * spatial_sd, mean + 3 * spatial_sd, cutoff))
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("site", "case_label", "instance", "parameter", "target_area_fraction",
                         "model_gpp", "fluxcom_mean", "fluxcom_spatial_sd",
                         "tolerance_lower", "tolerance_upper", "fluxcom_cutoff"))
        writer.writerows(output)
    print(f"Saved {len(output)} GPP spatial tolerances to {args.output}")


if __name__ == "__main__":
    main()
