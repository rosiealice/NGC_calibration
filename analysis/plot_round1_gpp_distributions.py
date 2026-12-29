#!/usr/bin/env python3
"""Compare FLUXCOM and WECANN summer GPP with round-one FATES history."""

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4
import numpy as np

from plot_round1_lai_distributions import find_history, latest_summer, model_curve


OBSERVATIONS = Path("/cluster/work/users/rosief/git/canopy_structure_download/"
                    "products/fluxcom/exports/2020")
WECANN = Path("/cluster/work/users/rosief/git/canopy_structure_download/"
              "products/wecann/exports/sites")
ARCHIVE = Path("/cluster/work/users/rosief/archive")
RUN_ROOT = Path("/cluster/work/users/rosief/noresm")
MONTHS = (6, 7, 8)
DAYS = np.array([30, 31, 31])
OBS_YEAR = 2020
WECANN_YEARS = range(2007, 2016)
FLUXCOM_TO_G_C_DAY = 12.011e-6 * 86400
FATES_TO_G_C_DAY = 1000 * 86400


def pixel_summer(gpp, counts, expected, area):
    """Return fully observed pixel summer means and geometric overlap areas."""
    gpp = np.asarray(gpp, dtype=float)
    counts = np.asarray(counts, dtype=float)
    expected = np.asarray(expected, dtype=float)
    area = np.asarray(area, dtype=float)
    if (gpp.ndim != 3 or counts.shape != gpp.shape or expected.shape != (3,)
            or gpp.shape[0] != 3 or area.shape != gpp.shape[1:]):
        raise ValueError("Unexpected FLUXCOM summer array dimensions")
    if (not np.isfinite(area).all() or np.any(area <= 0)
            or not np.isfinite(expected).all() or np.any(expected != DAYS * 24)
            or not np.isfinite(counts).all() or np.any(counts < 0)
            or np.any(counts > expected[:, None, None])):
        raise ValueError("Invalid FLUXCOM areas or hourly counts")
    if np.any((counts > 0) & ~np.isfinite(gpp)):
        raise ValueError("FLUXCOM GPP is missing despite positive valid-hour count")
    valid = np.all((counts == expected[:, None, None]) & np.isfinite(gpp), axis=0)
    if not valid.any():
        raise ValueError("No FLUXCOM pixels have complete summer GPP")
    means = np.average(gpp[:, valid], axis=0, weights=DAYS) * FLUXCOM_TO_G_C_DAY
    return means, area[valid], float(area[valid].sum() / area.sum()), valid


def read_observation(path, site):
    with netCDF4.Dataset(path) as ds:
        if ds.getncattr("site") != site or int(ds.getncattr("year")) != OBS_YEAR:
            raise ValueError(f"{path}: unexpected site or year")
        if ds["gpp"].units != "umolCO2 m-2 s-1":
            raise ValueError(f"{path}: unexpected GPP units {ds['gpp'].units}")
        if (ds["gpp"].dimensions != ("time", "lat", "lon")
                or ds["valid_hour_count"].dimensions != ("time", "lat", "lon")
                or ds["overlap_area"].dimensions != ("lat", "lon")
                or ds["expected_hour_count"].dimensions != ("time",)):
            raise ValueError(f"{path}: unexpected FLUXCOM dimensions")
        time = ds["time"]
        dates = netCDF4.num2date(time[:], time.units, calendar=getattr(time, "calendar", "standard"))
        indexes = []
        for month in MONTHS:
            matches = [i for i, dt in enumerate(dates)
                       if (dt.year, dt.month, dt.day) == (OBS_YEAR, month, 1)]
            if len(matches) != 1:
                raise ValueError(f"{path}: expected one time record for {OBS_YEAR}-{month:02d}")
            indexes.append(matches[0])
        gpp = np.ma.filled(ds["gpp"][indexes, :, :], np.nan)
        counts = np.ma.filled(ds["valid_hour_count"][indexes, :, :].astype(float), np.nan)
        expected = np.ma.filled(ds["expected_hour_count"][indexes].astype(float), np.nan)
        area = np.ma.filled(ds["overlap_area"][:], np.nan)
        land = np.ma.filled(ds["land_fraction"][:], np.nan)
        values, weights, coverage, valid = pixel_summer(gpp, counts, expected, area)
        lat = np.ma.filled(ds["lat"][:], np.nan)
        lon = np.ma.filled(ds["lon"][:], np.nan)
        if (lat.shape != (area.shape[0],) or lon.shape != (area.shape[1],)
                or not np.isfinite(lat).all() or not np.isfinite(lon).all()):
            raise ValueError(f"{path}: invalid pixel coordinates")
        latitude, longitude = np.meshgrid(lat, lon, indexing="ij")
        pixels = list(zip(latitude[valid], longitude[valid], values, weights))
        return pixels, coverage, not np.isfinite(land).any()


def read_wecann(path, site, footprint):
    with netCDF4.Dataset(path) as ds:
        if ds.getncattr("site") != site:
            raise ValueError(f"{path}: unexpected site")
        bounds = np.asarray(ds.getncattr("footprint_west_south_east_north"), dtype=float)
        if bounds.shape != (4,) or not np.allclose(bounds, footprint, rtol=0, atol=1e-8):
            raise ValueError(f"{path}: WECANN and FLUXCOM footprints do not match")
        if (ds["GPP"].dimensions != ("time", "lon", "lat")
                or ds["overlap_area"].dimensions != ("lon", "lat")
                or ds["GPP"].units != "gC/m^2/day"):
            raise ValueError(f"{path}: unexpected WECANN GPP dimensions or units")
        time = ds["time"]
        dates = netCDF4.num2date(time[:], time.units, calendar=getattr(time, "calendar", "standard"))
        indexes = []
        for year in WECANN_YEARS:
            for month in MONTHS:
                matches = [i for i, dt in enumerate(dates)
                           if (dt.year, dt.month, dt.day) == (year, month, 1)]
                if len(matches) != 1:
                    raise ValueError(f"{path}: expected one WECANN record for {year}-{month:02d}")
                indexes.append(matches[0])
        values = np.ma.filled(ds["GPP"][indexes, :, :], np.nan)
        area = np.ma.filled(ds["overlap_area"][:], np.nan)
        if (values.shape != (len(indexes), *area.shape) or not np.isfinite(area).all()
                or np.any(area <= 0)):
            raise ValueError(f"{path}: invalid WECANN pixel areas or dimensions")
        valid = np.isfinite(values).all(axis=0)
        if not valid.any():
            raise ValueError(f"{path}: no WECANN pixels have all nine complete summers")
        summer_means = np.average(values[:, valid], axis=0,
                                  weights=np.tile(DAYS, len(WECANN_YEARS)))
        return (float(np.average(summer_means, weights=area[valid])),
                float(area[valid].sum() / area.sum()))


def read_month(path):
    with netCDF4.Dataset(path) as ds:
        for name in ("FATES_GPP", "FATES_GPP_PF"):
            if ds[name].units != "kg m-2 s-1":
                raise ValueError(f"{path}: unexpected {name} units {ds[name].units}")
        gpp, area, total = ds["FATES_GPP_PF"], ds["FATES_NOCOMP_PATCHAREA_PF"], ds["FATES_GPP"]
        if (gpp.dimensions != ("time", "fates_levpft", "lndgrid")
                or area.dimensions != gpp.dimensions or area.shape != gpp.shape
                or total.dimensions != ("time", "lndgrid") or total.shape != (1, 1)
                or gpp.shape[0] != 1 or gpp.shape[2] != 1):
            raise ValueError(f"{path}: unexpected FATES GPP or patch area dimensions")
        labels = np.ma.filled(ds["fates_levpft"][:].astype(float), np.nan)
        pft_gpp = np.ma.filled(gpp[0, :, 0], np.nan).astype(float)
        pft_area = np.ma.filled(area[0, :, 0], np.nan).astype(float)
        site_gpp = float(np.ma.filled(total[0, 0], np.nan))
        if (labels.shape != pft_gpp.shape or not np.isfinite(labels).all()
                or not np.isfinite(pft_gpp).all() or not np.isfinite(pft_area).all()
                or not math.isfinite(site_gpp) or np.any(pft_area < 0)):
            raise ValueError(f"{path}: invalid FATES GPP or patch area")
        return labels, pft_gpp, pft_area, site_gpp


def seasonal_model(months):
    labels = months[0][0]
    if any(not np.array_equal(month[0], labels) for month in months):
        raise ValueError("PFT coordinates differ between months")
    gpp = np.average([month[1] for month in months], axis=0, weights=DAYS)
    area = np.average([month[2] for month in months], axis=0, weights=DAYS)
    total = float(np.average([month[3] for month in months], weights=DAYS)) * FATES_TO_G_C_DAY
    if np.any((area == 0) & (gpp != 0)):
        raise ValueError("PFT GPP contribution without matching patch area")
    if not 0 < area.sum() <= 1 + 1e-5:
        raise ValueError(f"Invalid total PFT patch area {area.sum()}")
    bins = [(float(label), float(value / weight * FATES_TO_G_C_DAY), float(weight))
            for label, value, weight in zip(labels, gpp, area) if weight > 0]
    return bins, total


def plot(sites, kind, output):
    ncols = min(3, len(sites))
    nrows = math.ceil(len(sites) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2 * ncols, 4.5 * nrows + 1), squeeze=False)
    colors = plt.get_cmap("tab20")
    for ax, site in zip(axes.flat, sites):
        for member in site["members"]:
            color = colors((member["instance"] - 1) % 20)
            label = member["parameter"].rsplit("_", 1)[-1]
            if kind == "pft":
                ax.step(*model_curve(member["bins"]), where="post", color=color,
                        linewidth=1, alpha=0.7, label=label)
            else:
                ax.axhline(member["total"], color=color, linewidth=1, alpha=0.7, label=label)
        pixels = [(i, pixel[2], pixel[3]) for i, pixel in enumerate(site["pixels"])]
        ax.step(*model_curve(pixels), where="post", color="black", linestyle="--",
                linewidth=2.5, label="FLUXCOM summer 2020", zorder=5)
        if site["wecann"] is not None:
            ax.axhline(site["wecann"], color="#d55e00", linestyle="-.",
                       linewidth=2.5, label="WECANN summers 2007–2015", zorder=6)
        ax.set_title(f"{site['label']} — model summer {site['year']}", loc="left")
        ax.text(0.02, 0.98, f"FLUXCOM complete: {site['coverage']:.1%} of footprint",
                transform=ax.transAxes, va="top", fontsize=8)
        ax.set_xlim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(sites):]:
        ax.set_visible(False)
    fig.supxlabel("Cumulative fraction of represented area", y=0.085)
    fig.supylabel("Summer mean GPP (g C m⁻² day⁻¹)", x=0.015)
    description = "PFT-class means" if kind == "pft" else "site means (horizontal lines)"
    fig.suptitle(f"Round 1 GPP: {description} vs FLUXCOM and WECANN", fontsize=16)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if "WECANN summers 2007–2015" not in labels:
        for ax in axes.flat[1:]:
            other_handles, other_labels = ax.get_legend_handles_labels()
            if "WECANN summers 2007–2015" in other_labels:
                index = other_labels.index("WECANN summers 2007–2015")
                handles.append(other_handles[index])
                labels.append(other_labels[index])
                break
    fig.legend(handles, labels, title="Ensemble members and GPP products", ncol=7,
               loc="lower center", bbox_to_anchor=(0.5, 0), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0.03, 0.11, 1, 0.95))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Restart plotter manifest")
    parser.add_argument("--outdir", type=Path, required=True, help="New output directory")
    parser.add_argument("--observations", type=Path, default=OBSERVATIONS)
    parser.add_argument("--wecann", type=Path, default=WECANN, help="WECANN site export directory")
    parser.add_argument("--archive-root", type=Path, default=ARCHIVE)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    args = parser.parse_args()
    if args.outdir.exists():
        parser.error(f"Output directory already exists: {args.outdir}")
    with args.manifest.open(newline="") as stream:
        entries = list(csv.DictReader(stream))
    if not entries:
        raise ValueError(f"{args.manifest}: empty manifest")
    sites, seen, missing, history_rows = {}, set(), set(), []
    for entry in entries:
        site, label = entry["site"], entry["case_label"]
        match = re.fullmatch(r"PFT(\d+)_f09_\d+", site)
        if not match:
            raise ValueError(f"{args.manifest}: invalid site {site}")
        instance = int(entry["instance"])
        if instance <= 0 or (site, instance) in seen:
            raise ValueError(f"{args.manifest}: invalid or duplicate instance {(site, instance)}")
        seen.add((site, instance))
        year = latest_summer(entry["restart_date"])
        if site in missing:
            continue
        if site not in sites:
            path = args.observations / f"fluxcom_x_base_gpp_{OBS_YEAR}_{site}.nc"
            if not path.is_file():
                print(f"{site} ({label}): no FLUXCOM export at {path}; skipping site", flush=True)
                missing.add(site)
                continue
            pixels, coverage, missing_land = read_observation(path, site)
            if missing_land:
                print(f"{site}: FLUXCOM land_fraction is entirely missing; using geometric overlap areas", flush=True)
            wecann_path = args.wecann / f"wecann_v1_{site}.nc"
            wecann, wecann_coverage = None, None
            if wecann_path.is_file():
                with netCDF4.Dataset(path) as ds:
                    footprint = np.asarray(ds.getncattr("footprint_west_south_east_north"), dtype=float)
                wecann, wecann_coverage = read_wecann(wecann_path, site, footprint)
                print(f"{site}: WECANN complete area {wecann_coverage:.1%} of footprint", flush=True)
            else:
                print(f"{site} ({label}): no WECANN export at {wecann_path}; omitting WECANN", flush=True)
            sites[site] = {"site": site, "label": label, "year": year,
                           "pixels": pixels, "observation_path": path,
                           "coverage": coverage, "wecann": wecann,
                           "wecann_coverage": wecann_coverage,
                           "wecann_path": wecann_path, "members": []}
        current = sites[site]
        if current["label"] != label or current["year"] != year:
            raise ValueError(f"{args.manifest}: inconsistent label or summer for {site}")
        case = f"{label}_ngc_r1_pft{match[1]}_ninst"
        paths = [find_history(case, instance, year, month, args.archive_root, args.run_root)
                 for month in MONTHS]
        bins, total = seasonal_model([read_month(path) for path in paths])
        parameter = Path(entry["parameter_file"]).stem
        current["members"].append({"instance": instance, "parameter": parameter,
                                   "bins": bins, "total": total})
        history_rows.extend((site, label, instance, parameter, year, month, path)
                            for month, path in zip(MONTHS, paths))
        print(f"{site}: instance {instance:04d}, summer {year}", flush=True)
    if not sites:
        raise ValueError("No sites have FLUXCOM observations")
    sites = list(sites.values())
    mappings = [{m["instance"]: m["parameter"].rsplit("_", 1)[-1]
                 for m in site["members"]} for site in sites]
    if any(mapping != mappings[0] for mapping in mappings[1:]):
        raise ValueError("Instance-to-member suffix mappings differ across sites; cannot use a shared legend")
    args.outdir.mkdir(parents=True)
    with (args.outdir / "model_gpp_pft.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("site", "case_label", "instance", "parameter", "model_year",
                         "pft", "gpp_g_c_m2_day", "site_area_fraction", "site_gpp_g_c_m2_day"))
        for site in sites:
            for member in site["members"]:
                for pft, gpp, area in member["bins"]:
                    writer.writerow((site["site"], site["label"], member["instance"],
                                     member["parameter"], site["year"], pft, gpp, area, member["total"]))
    with (args.outdir / "fluxcom_gpp_pixels.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("site", "case_label", "source", "complete_fraction_of_footprint",
                         "latitude", "longitude", "gpp_g_c_m2_day", "overlap_area_m2"))
        for site in sites:
            for lat, lon, gpp, area in site["pixels"]:
                writer.writerow((site["site"], site["label"], site["observation_path"],
                                 site["coverage"], lat, lon, gpp, area))
    with (args.outdir / "history_manifest.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("site", "case_label", "instance", "parameter", "year", "month", "history_file"))
        writer.writerows(history_rows)
    with (args.outdir / "wecann_gpp.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("site", "case_label", "source", "summer_years", "gpp_g_c_m2_day",
                         "complete_fraction_of_footprint"))
        for site in sites:
            if site["wecann"] is not None:
                writer.writerow((site["site"], site["label"], site["wecann_path"], "2007-2015",
                                 site["wecann"], site["wecann_coverage"]))
    for kind in ("pft", "site"):
        plot(sites, kind, args.outdir / f"round1_gpp_{kind}.png")
    print(f"Saved GPP comparisons to {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
