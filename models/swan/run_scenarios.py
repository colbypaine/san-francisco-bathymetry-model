"""Run SWAN (stationary, spherical coordinates) across the SF Bar for a grid of swell scenarios,
with real SFBOFS tidal currents and water levels.

Usage:
    python -m models.swan.run_scenarios --grids data/processed --out runs/swan \
        --dirs 230 250 270 290 310 --periods 10 14 18 --hs 3 --tides ebb slack flood --mpi 4

Requires the `swan` executable (conda-forge package `swan`, or a native build on macOS):
    micromamba create -n swan -c conda-forge swan    # linux-64 / osx-64 builds exist

Each run writes runs/swan/<id>/out.mat (HSIGN, TPS, DIR, TM01, DSPR, QB) on the computational grid,
and the results are packed by pipeline/pack_web.py.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pathlib
import shutil
import subprocess
import time

import numpy as np

TIDE_FRAMES_DOC = "tide states are picked from the Golden Gate depth-averaged current in the SFBOFS series"


def pick_tide_frames(gate: dict) -> dict[str, int]:
    s = np.array(gate["flood_positive"])
    return {"flood": int(s.argmax()), "ebb": int(s.argmin()), "slack": int(np.abs(s).argmin())}


def write_field(path: pathlib.Path, arr: np.ndarray) -> None:
    # SWAN idla=4: rows start at the lower-left (south) corner, free format
    np.savetxt(path, arr, fmt="%.3f")


def swan_input(meta: dict, hs: float, tp: float, dirn: float, spread: float, wlev: bool, cur: bool) -> str:
    nx, ny = meta["nx"], meta["ny"]
    xl, yl = meta["east"] - meta["west"], meta["north"] - meta["south"]
    grid = f"{meta['west']} {meta['south']} 0. {xl:.6f} {yl:.6f} {nx - 1} {ny - 1}"
    # INPGRID takes mesh counts and spacing, not lengths
    igrid = f"{meta['west']} {meta['south']} 0. {nx - 1} {ny - 1} {meta['res']:.9f} {meta['res']:.9f}"
    lines = [
        "PROJECT 'sfbar' '01'",
        "SET LEVEL 0. NAUTICAL",
        "MODE STATIONARY TWODIMENSIONAL",
        "COORDINATES SPHERICAL CCM",
        f"CGRID REGULAR {grid} CIRCLE 36 0.035 1.0 34",
        f"INPGRID BOTTOM REGULAR {igrid}",
        "READINP BOTTOM -1. 'bottom.dat' 4 0 FREE",
    ]
    if wlev:
        lines += [f"INPGRID WLEV REGULAR {igrid}", "READINP WLEV 1. 'wlev.dat' 4 0 FREE"]
    if cur:
        lines += [f"INPGRID CURRENT REGULAR {igrid}", "READINP CURRENT 1. 'current.dat' 4 0 FREE"]
    lines += [
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        *[f"BOUNDSPEC SIDE {side} CCW CONSTANT PAR {hs} {tp} {dirn} {spread}" for side in ("W", "N", "S")],
        "GEN3 KOMEN",
        "OFF QUAD",  # swell only, no local wind: quadruplets and whitecapping off
        "OFF WCAP",
        "BREAKING CONSTANT 1.0 0.73",
        "FRICTION JONSWAP CONSTANT 0.038",
        "TRIAD",
        "PROP BSBT",
        "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 40 0.01",
        "BLOCK 'COMPGRID' NOHEADER 'out.mat' LAY 3 HSIGN TPS DIR TM01 DSPR QB",
        "COMPUTE",
        "STOP",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grids", default="data/processed")
    ap.add_argument("--out", default="runs/swan")
    ap.add_argument("--dirs", type=float, nargs="+", default=[230, 250, 270, 290, 310])
    ap.add_argument("--periods", type=float, nargs="+", default=[10, 14, 18])
    ap.add_argument("--hs", type=float, nargs="+", default=[3.0])
    ap.add_argument("--tides", nargs="+", default=["ebb", "slack", "flood"])
    ap.add_argument("--spread", type=float, default=15.0, help="directional spread, deg (swell ~10-20)")
    ap.add_argument("--no-current", action="store_true", help="also run each case with currents off")
    ap.add_argument("--mpi", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--swan", default=shutil.which("swanrun") or "swanrun")
    a = ap.parse_args()

    g = pathlib.Path(a.grids)
    meta = json.loads((g / "grid_swan_regional.json").read_text())
    elev = np.load(g / "grid_swan_regional.npy")
    cur = np.load(g / "currents_swan_regional.npz")
    frames = pick_tide_frames(json.loads(str(cur["gate"])))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cases = list(itertools.product(a.tides, a.dirs, a.periods, a.hs, [True] + ([False] if a.no_current else [])))
    index = []
    for k, (tide, dirn, tp, hs, with_cur) in enumerate(cases, 1):
        rid = f"{tide}_d{int(dirn)}_t{int(tp)}_h{hs:g}" + ("" if with_cur else "_nocur")
        rd = out / rid
        index.append(dict(id=rid, tide=tide, dir=dirn, tp=tp, hs=hs, current=with_cur, frame=frames[tide],
                          time=str(cur["times"][frames[tide]])))
        if (rd / "out.mat").exists():
            print(f"[{k}/{len(cases)}] {rid} done already")
            continue
        rd.mkdir(exist_ok=True)
        f = frames[tide]
        write_field(rd / "bottom.dat", elev)
        write_field(rd / "wlev.dat", cur["zeta"][f])
        if with_cur:
            write_field(rd / "current.dat", np.vstack([cur["u"][f], cur["v"][f]]))
        (rd / "sfbar.swn").write_text(swan_input(meta, hs, tp, dirn, a.spread, True, with_cur))
        t0 = time.time()
        cmd = [a.swan, "-input", "sfbar"] + (["-mpi", str(a.mpi)] if a.mpi > 1 else [])
        r = subprocess.run(cmd, cwd=rd, capture_output=True, text=True)
        ok = (rd / "out.mat").exists()
        print(f"[{k}/{len(cases)}] {rid}: {'ok' if ok else 'FAILED'} in {time.time() - t0:.0f} s")
        if not ok:
            print(r.stdout[-2000:], r.stderr[-2000:])
            err = rd / "Errfile"
            if err.exists():
                print(err.read_text()[-2000:])
        for tmp in ("bottom.dat", "wlev.dat", "current.dat"):
            (rd / tmp).unlink(missing_ok=True)
    (out / "index.json").write_text(json.dumps(dict(cases=index, frames=frames, note=TIDE_FRAMES_DOC), indent=2))


if __name__ == "__main__":
    main()
