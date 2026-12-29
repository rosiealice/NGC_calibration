#!/usr/bin/env python3
"""Screen f09 candidates using sampled WorldCover, ECHOSAT and CTrees pixels."""

import argparse
import csv
from pathlib import Path

import ee
import netCDF4
import numpy as np


WORLD_COVER = "ESA/WorldCover/v200"
ECHOSAT = "projects/ai4forest/assets/echosat"
CTREES = "projects/sat-io/open-datasets/CTREES-GLOBAL-AGB-100M/ctrees_global_agb_100m_2020"
SCALE = 250
FIELDS = (
    "restart_grid_1based", "latitude", "longitude", "total_area_m2",
    "worldcover_valid_fraction", "worldcover_tree_fraction",
    "worldcover_water_fraction", "echosat_valid_fraction",
    "echosat_height_ge_5m_fraction", "ctrees_valid_fraction",
    "ctrees_positive_fraction",
)


def footprint(domain, row):
    j, i = int(row["f09_j_1based"]) - 1, int(row["f09_i_1based"]) - 1
    lat, lon = float(row["latitude"]), float(row["longitude"])
    domain_lat = float(domain["yc"][j, i])
    domain_lon = float(domain["xc"][j, i])
    if abs(domain_lat - lat) > 1e-6 or abs((domain_lon - lon + 180) % 360 - 180) > 1e-6:
        raise ValueError(f"Domain centre mismatch for cell {row['restart_grid_1based']}")

    def vertices(name):
        variable = domain[name]
        selection = tuple(slice(None) if dim == "nv" else {"nj": j, "ni": i}[dim]
                          for dim in variable.dimensions)
        values = np.ma.asarray(variable[selection])
        if values.shape != (4,) or np.ma.getmaskarray(values).any():
            raise ValueError(f"Invalid {name} vertices for cell {row['restart_grid_1based']}")
        return np.asarray(values, dtype=float)

    xs = (vertices("xv") + 180) % 360 - 180
    ys = vertices("yv")
    if not np.isfinite(xs).all() or not np.isfinite(ys).all() or np.ptp(xs) > 180:
        raise ValueError(f"Invalid or antimeridian-crossing footprint for {row['restart_grid_1based']}")
    ring = [[float(x), float(y)] for x, y in zip(xs, ys)]
    return ring + [ring[0]]


def summarize(ring, worldcover, echosat, ctrees):
    geometry = ee.Geometry.Polygon([ring], proj="EPSG:4326", geodesic=False)
    height = echosat.filterBounds(geometry).sort("system:index").mosaic().select("b3").divide(100)
    cover = worldcover.select("Map")
    agb = ctrees.select("agb")
    conditions = {
        "worldcover_valid_fraction": cover.mask(),
        "worldcover_tree_fraction": cover.eq(10),
        "worldcover_water_fraction": cover.eq(80),
        "echosat_valid_fraction": height.mask(),
        "echosat_height_ge_5m_fraction": height.gte(5),
        "ctrees_valid_fraction": agb.mask().And(agb.neq(-9999)),
        "ctrees_positive_fraction": agb.gt(0).And(agb.neq(-9999)),
    }
    area = ee.Image.pixelArea()
    bands = area.rename("total_area_m2")
    for name, condition in conditions.items():
        bands = bands.addBands(area.multiply(condition.unmask(0)).rename(name))
    result = bands.reduceRegion(
        reducer=ee.Reducer.sum(), geometry=geometry, crs="EPSG:4326",
        scale=SCALE, maxPixels=1e9, tileScale=4,
    ).getInfo()
    total = result["total_area_m2"]
    if total is None or not np.isfinite(total) or total <= 0:
        raise ValueError("Invalid sampled footprint area")
    fractions = {}
    for name in conditions:
        value = result.get(name)
        if value is None or not np.isfinite(value) or value < 0 or value > total * (1 + 1e-8):
            raise ValueError(f"Invalid area for {name}: {value}")
        fractions[name] = value / total
    return {"total_area_m2": total, **fractions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--domain", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Limit rows for a pilot run")
    args = parser.parse_args()
    if args.output.exists() or (args.limit is not None and args.limit < 1):
        parser.error("Output must not exist and limit must be positive")
    with args.candidates.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        parser.error("Candidate table is empty")
    ee.Initialize()
    worldcover = ee.ImageCollection(WORLD_COVER).first()
    echosat = ee.ImageCollection(ECHOSAT)
    ctrees = ee.Image(CTREES)
    results = []
    with netCDF4.Dataset(args.domain) as domain:
        for row in rows:
            cell = row["restart_grid_1based"]
            result = summarize(footprint(domain, row), worldcover, echosat, ctrees)
            results.append({name: row[name] for name in ("restart_grid_1based", "latitude", "longitude")}
                           | result)
            print(f"{cell}: tree={result['worldcover_tree_fraction']:.3f}, "
                  f"ECHOSAT coverage={result['echosat_valid_fraction']:.3f}", flush=True)
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {len(results)} candidates to {args.output}", flush=True)


if __name__ == "__main__":
    main()
