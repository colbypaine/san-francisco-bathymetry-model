"""Pack processed grids into compact binary files for the web viewer.

Usage:
    python -m pipeline.pack_web --processed data/processed --swan runs/swan --out web/public/data

Writes
    terrain.bin   int16 elevation in decimetres (NAVD88), row 0 = south, nx*ny
    currents.bin  int8 depth-averaged currents, 0.025 m/s units, [frame][u|v][row][col]
    swan.bin      per SWAN run: uint8 Hs (0.02 m units, 255 = dry), int8 mean dir offset (2 deg units), uint8 Tp (0.1 s)
    meta.json     grid geometry, times, Golden Gate series, SWAN run index
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np


def scan_runs(swan_dir: pathlib.Path, cur) -> list[dict]:
    """Finished SWAN runs, read from directory names like ebb_d290_t14_h3[_nocur] (works mid-batch)."""
    import re

    gate = json.loads(str(cur["gate"]))
    s = np.array(gate["flood_positive"])
    frames = {"flood": int(s.argmax()), "ebb": int(s.argmin()), "slack": int(np.abs(s).argmin())}
    pat = re.compile(r"^(ebb|flood|slack)_d(\d+)_t(\d+)_h([\d.]+)(_nocur)?$")
    out = []
    for d in sorted(swan_dir.glob("*/out.mat")):
        m = pat.match(d.parent.name)
        if not m:
            continue
        tide = m.group(1)
        out.append(dict(id=d.parent.name, tide=tide, dir=float(m.group(2)), tp=float(m.group(3)), hs=float(m.group(4)),
                        current=m.group(5) is None, time=str(cur["times"][frames[tide]])))
    order = {"ebb": 0, "slack": 1, "flood": 2}
    return sorted(out, key=lambda r: (r["dir"], r["tp"], order[r["tide"]], not r["current"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--swan", default="runs/swan")
    ap.add_argument("--out", default="web/public/data")
    a = ap.parse_args()
    p, out = pathlib.Path(a.processed), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tmeta = json.loads((p / "grid_overview.json").read_text())
    z = np.load(p / "grid_overview.npy")
    (np.clip(np.round(z * 10), -32000, 32000).astype("<i2")).tofile(out / "terrain.bin")

    patches = []
    for f in sorted(p.glob("grid_coast_*.json")):
        pm = json.loads(f.read_text())
        pz = np.load(f.with_suffix(".npy"))
        (np.clip(np.round(pz * 10), -32000, 32000).astype("<i2")).tofile(out / f"{pm['name']}.bin")
        patches.append(dict(name=pm["name"], west=pm["west"], east=pm["east"], south=pm["south"],
                            north=pm["north"], nx=pm["nx"], ny=pm["ny"], scale=0.1))

    c = np.load(p / "currents_overview.npz")
    uv = np.stack([c["u"], c["v"]], axis=1)  # t, 2, ny, nx
    np.clip(np.round(uv / 0.025), -127, 127).astype(np.int8).tofile(out / "currents.bin")
    gate = json.loads(str(c["gate"]))

    meta = dict(
        terrain=dict(west=tmeta["west"], east=tmeta["east"], south=tmeta["south"], north=tmeta["north"],
                     nx=tmeta["nx"], ny=tmeta["ny"], scale=0.1, units="m NAVD88"),
        currents=dict(lon0=float(c["lon"][0]), lon1=float(c["lon"][-1]), lat0=float(c["lat"][0]),
                      lat1=float(c["lat"][-1]), nx=int(c["lon"].size), ny=int(c["lat"].size),
                      nt=int(uv.shape[0]), scale=0.025, times=[str(t) for t in c["times"]]),
        gate=gate,
        patches=patches,
        sources=["NOAA NCEI CUDEM 1/9 arc-second topobathy", "NOAA SFBOFS (FVCOM) hourly forecast fields"],
    )

    swan_dir = pathlib.Path(a.swan)
    runs = []
    cases = scan_runs(swan_dir, c)
    if cases:
        from scipy.io import loadmat

        smeta = json.loads((p / "grid_swan_regional.json").read_text())
        blobs = []
        for case in cases:
            f = swan_dir / case["id"] / "out.mat"
            if not f.exists():
                continue
            m = loadmat(f)
            hs, dr, tp = m["Hsig"], m["Dir"], m["TPsmoo"] if "TPsmoo" in m else m.get("RTpeak")
            dry = ~np.isfinite(hs) | (hs <= 0) | (hs < -900)
            h8 = np.where(dry, 255, np.clip(np.round(hs / 0.02), 0, 254)).astype(np.uint8)
            dd = ((dr - case["dir"] + 180) % 360) - 180  # offset from offshore direction
            d8 = np.where(dry, 0, np.clip(np.round(dd / 2), -127, 127)).astype(np.int8)
            t8 = np.where(dry | ~np.isfinite(tp), 0, np.clip(np.round(tp / 0.1), 0, 255)).astype(np.uint8)
            blobs.append(np.stack([h8, d8.view(np.uint8), t8]))
            runs.append({k: case[k] for k in ("id", "tide", "dir", "tp", "hs", "current", "time")})
        if blobs:
            np.stack(blobs).tofile(out / "swan.bin")
            meta["swan"] = dict(west=smeta["west"], east=smeta["east"], south=smeta["south"], north=smeta["north"],
                                nx=smeta["nx"], ny=smeta["ny"], runs=runs,
                                layout="[run][hs,dir,tp][row south->north][col west->east]")
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"terrain {z.shape}, currents {uv.shape}, swan runs {len(runs)} -> {out}")


if __name__ == "__main__":
    main()
