"""Set up a ~5 m phase-resolving surf-zone run (FUNWAVE-TVD, Boussinesq) at a spot, driven by the
nested 25 m SWAN run for the same swell, tide and currents.

Usage:
    python -m models.funwave.setup_spot --spot ocean_beach --run ebb_d290_t14_h3 \
        --grids data/processed --swan-nest runs/swan_nest --out runs/funwave
    cd runs/funwave/ocean_beach/ebb_d290_t14_h3 && mpirun -np 8 /path/to/funwave input.txt

FUNWAVE is Cartesian, so each spot gets a local x (east) / y (north) frame in metres with the ocean on
the west (x = 0) side. The irregular wavemaker (WK_IRR, TMA spectrum) sits in ~13-16 m depth near the
western edge; Hs, peak period, mean direction and spread are read from the SWAN nest along that line.
Sponges absorb waves on the west, north and south edges. Water level comes from the same SFBOFS hour.

Bathymetry: the CUDEM 1/3" (~10 m) close-up grid (grid_coast_<spot>), bilinear to the run's 5 m cells.
That's as fine as the survey data, and today's sandbars only appear once bathy/apply_bars.py has run.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np

SPOTS = {
    # Middle Beach (Ortega/Moraga) up through Judah, Beach Chalet and Kelly's Cove
    "ocean_beach": dict(grid="coast_ocean_beach", nest="nest_ocean_beach",
                        west=-122.535, east=-122.503, south=37.748, north=37.779),
}
DX = 5.0
SPONGE = 200.0


def bilinear(meta: dict, arr: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    from scipy.interpolate import RegularGridInterpolator

    glon = np.linspace(meta["west"], meta["east"], meta["nx"])
    glat = np.linspace(meta["south"], meta["north"], meta["ny"])
    f = RegularGridInterpolator((glat, glon), arr, bounds_error=False, fill_value=None)
    return f(np.c_[lat.ravel(), lon.ravel()]).reshape(lat.shape)


def main() -> None:
    from scipy.io import loadmat

    ap = argparse.ArgumentParser()
    ap.add_argument("--spot", default="ocean_beach", choices=list(SPOTS))
    ap.add_argument("--run", default="ebb_d290_t14_h3")
    ap.add_argument("--grids", default="data/processed")
    ap.add_argument("--swan-nest", default="runs/swan_nest")
    ap.add_argument("--out", default="runs/funwave")
    ap.add_argument("--hs-scale", type=float, default=1.0, help="scale offshore Hs, e.g. 0.6 for a 6 ft day")
    ap.add_argument("--time", type=float, default=900.0, help="simulated seconds")
    ap.add_argument("--procs", type=int, nargs=2, default=[2, 2], help="PX PY (MPI tiles)")
    a = ap.parse_args()

    sp = SPOTS[a.spot]
    g = pathlib.Path(a.grids)
    lat0 = 0.5 * (sp["south"] + sp["north"])
    mx = 111320.0 * math.cos(math.radians(lat0))
    my = 110950.0
    Lx, Ly = (sp["east"] - sp["west"]) * mx, (sp["north"] - sp["south"]) * my
    M, N = int(Lx // DX), int(Ly // DX)
    x = np.arange(M) * DX
    y = np.arange(N) * DX
    lon = sp["west"] + x / mx
    lat = sp["south"] + y / my
    LON, LAT = np.meshgrid(lon, lat)

    gm = json.loads((g / f"grid_{sp['grid']}.json").read_text())
    z = bilinear(gm, np.load(g / f"grid_{sp['grid']}.npy").astype(float), LON, LAT)

    tide = a.run.split("_")[0]
    cur = np.load(g / "currents_swan_regional.npz")
    s = np.array(json.loads(str(cur["gate"]))["flood_positive"])
    frame = {"flood": int(s.argmax()), "ebb": int(s.argmin()), "slack": int(np.abs(s).argmin())}[tide]
    cm = dict(west=float(cur["lon"][0]), east=float(cur["lon"][-1]), south=float(cur["lat"][0]),
              north=float(cur["lat"][-1]), nx=cur["lon"].size, ny=cur["lat"].size)
    wl = float(np.nanmean(bilinear(cm, cur["zeta"][frame], LON[:, :5], LAT[:, :5])))
    depth = wl - z  # FUNWAVE: depth positive down from still water; land negative

    # wavemaker: westernmost column (inside the sponge's lee) that is at least 12 m deep everywhere
    deep = depth[:, :].min(axis=0)
    i_wk = int(np.argmax((x > SPONGE + 40) & (deep < 1e9)))
    for i in range(int((SPONGE + 40) // DX), M // 2):
        if depth[:, i].min() > 12.0:
            i_wk = i
    xc_wk = float(x[i_wk])
    dep_wk = float(np.median(depth[:, i_wk]))

    nm = json.loads((g / f"grid_{sp['nest']}.json").read_text())
    sw = loadmat(pathlib.Path(a.swan_nest) / sp["nest"] / a.run / "out.mat")
    line_lon, line_lat = LON[:, i_wk], LAT[:, i_wk]
    def at(k):
        v = np.where(sw[k] < -900, np.nan, sw[k])
        return bilinear(nm, v, line_lon[None, :], line_lat[None, :])[0]
    hs = float(np.nanmean(at("Hsig"))) * a.hs_scale
    tp = float(np.nanmedian(at("TPsmoo")))
    r = np.deg2rad(at("Dir"))
    dfrom = math.degrees(math.atan2(np.nanmean(np.sin(r)), np.nanmean(np.cos(r)))) % 360
    spread = float(np.clip(np.nanmean(at("Dspr")), 5, 20))
    prop = (dfrom + 180) % 360            # nautical bearing the waves travel toward
    theta = ((90 - prop) + 180) % 360 - 180  # FUNWAVE: degrees counter-clockwise from +x (east)

    rd = pathlib.Path(a.out) / a.spot / a.run
    rd.mkdir(parents=True, exist_ok=True)
    np.savetxt(rd / "depth.txt", depth, fmt="%.3f")
    inp = f"""TITLE = {a.spot}_{a.run}
PX = {a.procs[0]}
PY = {a.procs[1]}
DEPTH_TYPE = DATA
DEPTH_FILE = depth.txt
RESULT_FOLDER = output/
Mglob = {M}
Nglob = {N}
TOTAL_TIME = {a.time:.1f}
PLOT_START_TIME = {max(0.0, a.time - 120.0):.1f}
PLOT_INTV = 1.0
PLOT_INTV_STATION = 0.5
SCREEN_INTV = 20.0
DX = {DX}
DY = {DX}
WAVEMAKER = WK_IRR
DEP_WK = {dep_wk:.2f}
Xc_WK = {xc_wk:.1f}
Yc_WK = 0.0
FreqPeak = {1 / tp:.5f}
FreqMin = {max(0.03, 0.5 / tp):.4f}
FreqMax = {min(0.35, 2.5 / tp):.4f}
Hmo = {hs:.3f}
GammaTMA = 3.3
ThetaPeak = {theta:.2f}
Sigma_Theta = {spread:.1f}
PERIODIC = F
DIFFUSION_SPONGE = F
FRICTION_SPONGE = T
DIRECT_SPONGE = T
Csp = 0.0
CDsponge = 1.0
Sponge_west_width = {SPONGE}
Sponge_east_width = 0.0
Sponge_south_width = {SPONGE}
Sponge_north_width = {SPONGE}
Cd = 0.0025
CFL = 0.4
FroudeCap = 1.0
MinDepth = 0.05
VISCOSITY_BREAKING = T
Cbrk1 = 0.65
Cbrk2 = 0.35
T_INTV_mean = {a.time / 2:.1f}
STEADY_TIME = {a.time / 3:.1f}
NumberStations = 0
DEPTH_OUT = T
ETA = T
U = F
V = F
MASK = T
Umean = T
Vmean = T
ETAmean = T
WaveHeight = T
"""
    (rd / "input.txt").write_text(inp)
    info = dict(spot=a.spot, run=a.run, M=M, N=N, dx=DX, west=sp["west"], south=sp["south"], east=float(lon[-1]),
                north=float(lat[-1]), lat0=lat0, water_level=wl, hs=hs, tp=tp, dir_from=dfrom, theta=theta,
                spread=spread, xc_wk=xc_wk, dep_wk=dep_wk, total_time=a.time)
    (rd / "setup.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
