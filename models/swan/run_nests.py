"""Run ~25 m nested SWAN grids at the surf spots, driven by the finished regional runs.

Usage:
    python -m models.swan.run_nests --grids data/processed --regional runs/swan --out runs/swan_nest --jobs 8

For each regional run (runs/swan/<id>/out.mat) and each nest grid (grid_nest_*.npy from bathy/build_grids.py):
  * bottom comes from the 25 m CUDEM nest grid,
  * tide level and depth-averaged currents are interpolated from the same SFBOFS hour as the regional run,
  * the boundary is the regional SWAN wave field (Hs, peak period, mean direction, spread) sampled along the
    nest edges in short segments, imposed as JONSWAP spectra (wet edge cells only).
The parametric boundary is lighter than full 2D spectral nesting (NESTOUT/BOUNDNEST1) and lets us nest the
existing runs without redoing them; it loses bimodal sea states, which the single-swell scenarios don't have.

Writes runs/swan_nest/<nest>/<run id>/out.mat. Runs that already finished are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SEG = 8  # boundary segment length, cells (~200 m)


def interp_grid(src_lon, src_lat, arr, lon, lat):
    from scipy.interpolate import RegularGridInterpolator

    f = RegularGridInterpolator((src_lat, src_lon), arr, bounds_error=False, fill_value=None)
    LON, LAT = np.meshgrid(lon, lat)
    return f(np.c_[LAT.ravel(), LON.ravel()]).reshape(LAT.shape)


def boundary_segments(nm: dict, rlon, rlat, reg: dict) -> list[str]:
    """BOUNDSPEC SEGMENT IJ lines along all four nest edges, from the regional wave field."""
    nx, ny = nm["nx"], nm["ny"]
    lon = np.linspace(nm["west"], nm["east"], nx)
    lat = np.linspace(nm["south"], nm["north"], ny)

    def sample(name, la, lo):
        a = reg[name]
        j = np.clip(np.round((la - rlat[0]) / (rlat[1] - rlat[0])).astype(int), 0, len(rlat) - 1)
        i = np.clip(np.round((lo - rlon[0]) / (rlon[1] - rlon[0])).astype(int), 0, len(rlon) - 1)
        return a[j, i]

    edges = [  # (i array, j array) of the edge cells
        (np.zeros(ny, int), np.arange(ny)),            # W
        (np.full(ny, nx - 1), np.arange(ny)),          # E
        (np.arange(nx), np.zeros(nx, int)),            # S
        (np.arange(nx), np.full(nx, ny - 1)),          # N
    ]
    lines = []
    for ii, jj in edges:
        la, lo = lat[jj], lon[ii]
        hs, tp, dr, ds = (sample(k, la, lo) for k in ("Hsig", "TPsmoo", "Dir", "Dspr"))
        wet = np.isfinite(hs) & (hs > 0.05) & np.isfinite(tp) & np.isfinite(dr)
        for s in range(0, len(ii) - 1, SEG):
            e = min(s + SEG, len(ii) - 1)
            w = wet[s:e + 1]
            if w.sum() < 2:
                continue
            h = float(hs[s:e + 1][w].mean())
            t = float(np.median(tp[s:e + 1][w]))
            rad = np.deg2rad(dr[s:e + 1][w])
            d = float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360)
            sp = float(np.clip(np.nanmean(ds[s:e + 1][w]), 4, 60))
            lines.append(f"BOUNDSPEC SEGMENT IJ {ii[s]} {jj[s]} {ii[e]} {jj[e]} CONSTANT PAR {h:.3f} {t:.2f} {d:.1f} {sp:.1f}")
    return lines


def swan_input(nm: dict, bnd: list[str]) -> str:
    nx, ny = nm["nx"], nm["ny"]
    xl, yl = nm["east"] - nm["west"], nm["north"] - nm["south"]
    igrid = f"{nm['west']} {nm['south']} 0. {nx - 1} {ny - 1} {nm['res']:.10f} {nm['res']:.10f}"
    return "\n".join([
        "PROJECT 'nest' '01'",
        "SET LEVEL 0. NAUTICAL",
        "MODE STATIONARY TWODIMENSIONAL",
        "COORDINATES SPHERICAL CCM",
        f"CGRID REGULAR {nm['west']} {nm['south']} 0. {xl:.6f} {yl:.6f} {nx - 1} {ny - 1} CIRCLE 36 0.035 1.0 34",
        f"INPGRID BOTTOM REGULAR {igrid}",
        "READINP BOTTOM -1. 'bottom.dat' 4 0 FREE",
        f"INPGRID WLEV REGULAR {igrid}",
        "READINP WLEV 1. 'wlev.dat' 4 0 FREE",
        f"INPGRID CURRENT REGULAR {igrid}",
        "READINP CURRENT 1. 'current.dat' 4 0 FREE",
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        *bnd,
        "GEN3 KOMEN",
        "OFF QUAD",
        "OFF WCAP",
        "BREAKING CONSTANT 1.0 0.73",
        "FRICTION JONSWAP CONSTANT 0.038",
        "TRIAD",
        "PROP BSBT",
        "NUMERIC STOPC 0.005 0.01 0.005 99.5 STAT 50 0.01",
        "BLOCK 'COMPGRID' NOHEADER 'out.mat' LAY 3 HSIGN TPS DIR TM01 DSPR QB",
        "COMPUTE",
        "STOP",
    ]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grids", default="data/processed")
    ap.add_argument("--regional", default="runs/swan")
    ap.add_argument("--out", default="runs/swan_nest")
    ap.add_argument("--nests", nargs="*", default=None, help="nest names, default all grid_nest_*")
    ap.add_argument("--runs", nargs="*", default=None, help="regional run ids, default all finished")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--swan", default=shutil.which("swan.exe") or "swan.exe")
    a = ap.parse_args()

    from scipy.io import loadmat

    g, rdir, out = pathlib.Path(a.grids), pathlib.Path(a.regional), pathlib.Path(a.out)
    cur = np.load(g / "currents_swan_regional.npz")
    clon, clat = cur["lon"], cur["lat"]
    frames = json.loads((rdir / "index.json").read_text())["frames"] if (rdir / "index.json").exists() else None
    if frames is None:
        s = np.array(json.loads(str(cur["gate"]))["flood_positive"])
        frames = {"flood": int(s.argmax()), "ebb": int(s.argmin()), "slack": int(np.abs(s).argmin())}
    rm = json.loads((g / "grid_swan_regional.json").read_text())
    rlon = np.linspace(rm["west"], rm["east"], rm["nx"])
    rlat = np.linspace(rm["south"], rm["north"], rm["ny"])

    nests = a.nests or [f.stem.replace("grid_", "") for f in sorted(g.glob("grid_nest_*.json"))]
    runs = a.runs or sorted(d.parent.name for d in rdir.glob("*/out.mat"))
    jobs = []
    for nest in nests:
        nm = json.loads((g / f"grid_{nest}.json").read_text())
        elev = np.load(g / f"grid_{nest}.npy")
        lon = np.linspace(nm["west"], nm["east"], nm["nx"])
        lat = np.linspace(nm["south"], nm["north"], nm["ny"])
        cache = {}
        for rid in runs:
            rd = out / nest / rid
            if (rd / "out.mat").exists():
                continue
            tide = rid.split("_")[0]
            f = frames[tide]
            if f not in cache:
                cache[f] = [interp_grid(clon, clat, cur[k][f], lon, lat) for k in ("zeta", "u", "v")]
            zeta, u, v = cache[f]
            reg = loadmat(rdir / rid / "out.mat")
            for k in ("Hsig", "TPsmoo", "Dir", "Dspr"):
                reg[k] = np.where(reg[k] < -900, np.nan, reg[k])
            rd.mkdir(parents=True, exist_ok=True)
            np.savetxt(rd / "bottom.dat", elev, fmt="%.2f")
            np.savetxt(rd / "wlev.dat", zeta, fmt="%.3f")
            np.savetxt(rd / "current.dat", np.vstack([u, v]), fmt="%.3f")
            (rd / "INPUT").write_text(swan_input(nm, boundary_segments(nm, rlon, rlat, reg)))
            jobs.append(rd)

    print(f"{len(jobs)} nested runs to do ({len(nests)} nests x {len(runs)} regional runs), {a.jobs} at a time")

    def run(rd: pathlib.Path) -> None:
        t0 = time.time()
        subprocess.run([a.swan], cwd=rd, capture_output=True, text=True)
        ok = (rd / "out.mat").exists()
        print(f"{rd.parent.name}/{rd.name}: {'ok' if ok else 'FAILED'} in {time.time() - t0:.0f} s", flush=True)
        if not ok and (rd / "PRINT").exists():
            print((rd / "PRINT").read_text()[-1500:])
        for tmp in ("bottom.dat", "wlev.dat", "current.dat"):
            (rd / tmp).unlink(missing_ok=True)

    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(run, jobs))


if __name__ == "__main__":
    main()
