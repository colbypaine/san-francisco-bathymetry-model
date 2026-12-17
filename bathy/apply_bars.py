"""Burn gridded sandbar surveys (data/processed/bars_<id>.npy from data/ingest/fetch_sandbars.py)
into the Ocean Beach close-up and nested SWAN grids, so the swell and surf runs see today's bars.

Usage:
    python -m bathy.apply_bars --processed data/processed --ids 4912 14673

Later ids win where surveys overlap. Survey cells replace CUDEM; a 60 m feather blends the edge so
the join doesn't make a false step. The original grids are kept as grid_<name>.cudem.npy.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

TARGETS = ("coast_ocean_beach", "nest_ocean_beach")
FEATHER_M = 60.0


def main() -> None:
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import distance_transform_edt

    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--ids", nargs="+", required=True, help="survey ids, oldest first")
    a = ap.parse_args()
    p = pathlib.Path(a.processed)
    for name in TARGETS:
        mf = p / f"grid_{name}.json"
        if not mf.exists():
            continue
        gm = json.loads(mf.read_text())
        orig = p / f"grid_{name}.cudem.npy"
        if not orig.exists():
            np.save(orig, np.load(p / f"grid_{name}.npy"))
        z = np.load(orig).astype(np.float64)
        lon = np.linspace(gm["west"], gm["east"], gm["nx"])
        lat = np.linspace(gm["south"], gm["north"], gm["ny"])
        LAT, LON = np.meshgrid(lat, lon, indexing="ij")
        for i in a.ids:
            bm = json.loads((p / f"bars_{i}.json").read_text())
            b = np.load(p / f"bars_{i}.npy")
            blon = np.linspace(bm["west"], bm["east"], bm["nx"])
            blat = np.linspace(bm["south"], bm["north"], bm["ny"])
            f = RegularGridInterpolator((blat, blon), b, method="nearest", bounds_error=False, fill_value=np.nan)
            s = f(np.c_[LAT.ravel(), LON.ravel()]).reshape(z.shape)
            have = np.isfinite(s)
            if not have.any():
                continue
            cell_m = gm["res"] * 111000 * np.cos(np.deg2rad(lat.mean()))
            w = np.clip(distance_transform_edt(have) * cell_m / FEATHER_M, 0, 1)
            z = np.where(have, w * s + (1 - w) * z, z)
            print(f"{name}: survey {i} covers {have.mean():.0%} of the grid")
        np.save(p / f"grid_{name}.npy", z.astype(np.float32))
        gm["sources"] = list(dict.fromkeys(gm.get("sources", []) + [f"NOAA Digital Coast lidar survey {i}" for i in a.ids]))
        mf.write_text(json.dumps(gm, indent=2))


if __name__ == "__main__":
    main()
