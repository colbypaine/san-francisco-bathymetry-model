"""Pack processed grids into compact binary files for the web viewer.

Usage:
    python -m pipeline.pack_web --processed data/processed --swan runs/swan --swan-nest runs/swan_nest --out web/public/data

Writes
    terrain.bin   int16 elevation in decimetres (NAVD88), row 0 = south, nx*ny
    currents.bin  int8 depth-averaged currents, 0.025 m/s units, [frame][u|v][row][col]
    swan.bin      per SWAN run: uint8 Hs (0.02 m units, 255 = dry), int8 mean dir offset (2 deg units), uint8 Tp (0.1 s)
    swan_nest_*.bin  same layout on each ~25 m nested grid, one block per run in meta.swan.runs order (255 = not run)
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


def encode_swan(f: pathlib.Path, offshore_dir: float) -> np.ndarray:
    """One SWAN out.mat -> [hs, dir offset, tp] uint8 planes."""
    from scipy.io import loadmat

    m = loadmat(f)
    hs, dr, tp = m["Hsig"], m["Dir"], m["TPsmoo"] if "TPsmoo" in m else m.get("RTpeak")
    dry = ~np.isfinite(hs) | (hs <= 0) | (hs < -900)
    h8 = np.where(dry, 255, np.clip(np.round(hs / 0.02), 0, 254)).astype(np.uint8)
    dd = ((dr - offshore_dir + 180) % 360) - 180  # offset from offshore direction
    d8 = np.where(dry, 0, np.clip(np.round(dd / 2), -127, 127)).astype(np.int8)
    t8 = np.where(dry | ~np.isfinite(tp), 0, np.clip(np.round(tp / 0.1), 0, 255)).astype(np.uint8)
    return np.stack([h8, d8.view(np.uint8), t8])


def pack_surf(fw_dir: pathlib.Path, out: pathlib.Path, frames: int = 60, stride: int = 1) -> list[dict]:
    """FUNWAVE surf-zone runs -> surf_<spot>_<run>.bin for the viewer.

    Layout: depth int16 (dm, + down, land < 0), Hsig uint8 (0.02 m, 255 = dry), then `frames` 1 s frames of
    int8 (eta in 0.05 m units << 1 | breaking bit), all on the run's grid thinned by `stride`, gzipped (the viewer inflates it).
    Breaking marks rising crests inside the saturated surf zone (Hs > 0.35 h)."""
    from models.funwave.setup_spot import SPONGE, SPOTS

    res = []
    order = list(SPOTS)
    shown_before = []  # (lon, lat) boxes-with-masks of domains already packed, which win where they overlap
    setups = sorted(fw_dir.glob("*/*/setup.json"), key=lambda f: order.index(f.parent.parent.name)
                    if f.parent.parent.name in order else 99)
    for sj in setups:
        rd = sj.parent
        info = json.loads(sj.read_text())
        etas = sorted((rd / "output").glob("eta_[0-9]*"))
        hsf = sorted((rd / "output").glob("Hsig_*"))
        if len(etas) < frames + 1 or not hsf:
            continue
        dep = np.loadtxt(rd / "depth.txt")
        sl = (slice(None, None, stride), slice(None, None, stride))
        hs = np.loadtxt(hsf[-1])
        ev = [np.loadtxt(f) for f in etas[-(frames + 1):]]
        E = np.array(ev)
        dry = (dep[None] + E) < 0.05
        rise = np.diff(E, axis=0)  # m per 1 s frame
        # 1 s frames smear the breaking front, so mark breaking from the run's own wave statistics instead:
        # the saturated surf zone (Hs > 0.35 x depth, Thornton & Guza-type) and, inside it, the rising crests.
        zone = (dep > 0.2) & np.isfinite(hs) & (hs > 0.35 * np.maximum(dep, 0.2))
        brk = zone[None] & (rise > 0.02) & (E[1:] > 0.05 * np.nan_to_num(hs)[None] + 0.05) & ~dry[1:]
        # hide the model's own machinery (sponges, the flattened wavemaker strip) and any cells an earlier
        # domain already shows, so overlapping domains don't fight in the viewer
        ny0, nx0 = dep.shape
        x = np.arange(nx0) * info["dx"]
        yy = np.arange(ny0) * info["dx"]
        sp = SPOTS.get(info["spot"], {})
        hide = np.zeros(dep.shape, bool)
        hide[:, x < info["xc_wk"] + 550.0] = True
        if sp.get("sponge_east"):
            hide[:, x > x[-1] - sp["sponge_east"]] = True
        if not sp.get("periodic"):
            hide[(yy < SPONGE) | (yy > yy[-1] - SPONGE), :] = True
        mx = 111320.0 * np.cos(np.radians(info["lat0"]))
        LON = info["west"] + x[None, :] / mx + 0 * yy[:, None]
        LAT = info["south"] + yy[:, None] / 110950.0 + 0 * x[None, :]
        for (bw, be, bs, bn, bshown, bnx, bny) in shown_before:
            inside = (LON > bw) & (LON < be) & (LAT > bs) & (LAT < bn)
            if inside.any():
                ii = np.clip(np.round((LON - bw) / (be - bw) * (bnx - 1)).astype(int), 0, bnx - 1)
                jj = np.clip(np.round((LAT - bs) / (bn - bs) * (bny - 1)).astype(int), 0, bny - 1)
                hide |= inside & bshown[jj, ii]
        shown_before.append((info["west"], info["west"] + x[-1] / mx, info["south"], info["south"] + yy[-1] / 110950.0,
                             ~hide & (dep > 0.05), nx0, ny0))
        q = np.clip(np.round(np.array(ev[1:]) / 0.05), -63, 63).astype(np.int16)
        e8 = ((q << 1) | brk.astype(np.int16)).astype(np.int8)
        e8[dry[1:] | hide[None]] = -128
        hs = np.where(hide, np.nan, hs)
        d16 = np.clip(np.round(dep * 10), -32000, 32000).astype("<i2")[sl]
        h8 = np.where((dep < 0.05) | ~np.isfinite(hs), 255, np.clip(np.round(hs / 0.02), 0, 254)).astype(np.uint8)[sl]
        name = f"surf_{info['spot']}_{info['run']}"
        import gzip

        (out / f"{name}.bin").unlink(missing_ok=True)
        with gzip.open(out / f"{name}.bin.gz", "wb", compresslevel=6) as f:
            f.write(d16.tobytes())
            f.write(h8.tobytes())
            f.write(np.ascontiguousarray(e8[(slice(None),) + sl]).tobytes())
        ny, nx = d16.shape
        dx = info["dx"] * stride
        res.append(dict(name=name, spot=info["spot"], label=info.get("label", info["spot"]), run=info["run"], nx=nx, ny=ny, dx=dx, frames=frames,
                        west=info["west"], south=info["south"], east=info["west"] + (nx - 1) * dx / (111320.0 * np.cos(np.radians(info["lat0"]))),
                        north=info["south"] + (ny - 1) * dx / 110950.0,
                        hs=info["hs"], tp=info["tp"], dir_from=info["dir_from"], water_level=info["water_level"]))
        print(f"surf {name}: {nx} x {ny} at {dx:.0f} m, {frames} frames, breaking cells/frame {brk.mean():.2%}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--swan", default="runs/swan")
    ap.add_argument("--swan-nest", default="runs/swan_nest")
    ap.add_argument("--funwave", default="runs/funwave")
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
        smeta = json.loads((p / "grid_swan_regional.json").read_text())
        blobs = []
        for case in cases:
            blobs.append(encode_swan(swan_dir / case["id"] / "out.mat", case["dir"]))
            runs.append({k: case[k] for k in ("id", "tide", "dir", "tp", "hs", "current", "time")})
        np.stack(blobs).tofile(out / "swan.bin")
        meta["swan"] = dict(west=smeta["west"], east=smeta["east"], south=smeta["south"], north=smeta["north"],
                            nx=smeta["nx"], ny=smeta["ny"], runs=runs, nests=[],
                            layout="[run][hs,dir,tp][row south->north][col west->east]")
        nest_dir = pathlib.Path(a.swan_nest)
        for f in sorted(p.glob("grid_nest_*.json")):
            nm = json.loads(f.read_text())
            done = [(nest_dir / nm["name"] / c["id"] / "out.mat") for c in cases]
            if not any(d.exists() for d in done):
                continue
            empty = np.zeros((3, nm["ny"], nm["nx"]), np.uint8)
            empty[0] = 255
            nb = [encode_swan(d, c["dir"]) if d.exists() else empty for d, c in zip(done, cases)]
            np.stack(nb).tofile(out / f"swan_{nm['name']}.bin")
            meta["swan"]["nests"].append(dict(name=nm["name"], west=nm["west"], east=nm["east"], south=nm["south"],
                                              north=nm["north"], nx=nm["nx"], ny=nm["ny"],
                                              done=[d.exists() for d in done]))
    meta["surf"] = pack_surf(pathlib.Path(a.funwave), out)
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"terrain {z.shape}, currents {uv.shape}, swan runs {len(runs)}, nests {[n['name'] for n in meta.get('swan', {}).get('nests', [])]} -> {out}")


if __name__ == "__main__":
    main()
