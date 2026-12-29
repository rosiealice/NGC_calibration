#!/usr/bin/env python3
"""Build height and equally weighted biomass spatial-tolerance intervals."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from round1_gpp_rmse_emulator import read_rows


def calculate(rows):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row["pft"], row["site"], row["case_label"], row["variable"], int(row["quartile"]))
        product = row["product"]
        if row["variable"] not in ("height", "biomass") or not 1 <= key[-1] <= 4 or (key, product) in seen:
            raise ValueError(f"Invalid or duplicate observation: {key}, {product}")
        seen.add((key, product))
        mean, sd = float(row["mean"]), float(row["within_quartile_spatial_sd"])
        if not math.isfinite(mean) or not math.isfinite(sd) or sd < 0:
            raise ValueError(f"Invalid observation mean or spatial SD: {key}, {product}")
        groups[key].append((product, mean, sd))
    result = []
    for key, items in sorted(groups.items()):
        if key[3] == "height" and len(items) != 1:
            raise ValueError(f"Expected one height product: {key}")
        mean = math.fsum(item[1] for item in items) / len(items)
        sd = math.fsum(item[2] for item in items) / len(items)
        result.append((*key, len(items), ";".join(sorted(item[0] for item in items)),
                       mean, sd, mean - 3 * sd, mean + 3 * sd))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    rows = calculate(read_rows(args.observations))
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pft", "site", "case_label", "variable", "quartile", "product_count", "products",
                         "mean", "mean_within_quartile_spatial_sd", "tolerance_lower", "tolerance_upper"))
        writer.writerows(rows)
    print(f"Saved {len(rows)} quartile spatial tolerances to {args.output}")


if __name__ == "__main__":
    main()
