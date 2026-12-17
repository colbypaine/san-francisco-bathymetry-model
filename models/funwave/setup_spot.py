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

Bathymetry: the native 3 m CUDEM averaged to ~5 m (grid_surf_*), bilinear to the run's cells. Today's
sandbars only appear once bathy/apply_bars.py has run.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np

SPOTS = {
    # Ocean Beach and Funston face a nearly straight shore, so they run alongshore-periodic (no side sponges to
    # drain the directional spread); the bathymetry is blended to the mean profile over the last 300 m.
    "lobos": dict(grid="surf_lobos", nest="nest_ocean_beach", label="Kelly's Cove, Seal Rocks and Point Lobos", depth_cap=40.0,
                  west=-122.540, east=-122.500, south=37.769, north=37.792),
    "ocean_beach": dict(grid="surf_ocean_beach", nest="nest_ocean_beach", label="Ocean Beach, Sloat to Kelly's",
                        west=-122.535, east=-122.503, south=37.748, north=37.779, periodic=True),
    "funston": dict(grid="surf_funston", nest="nest_funston", label="Sloat to Fort Funston",
                    west=-122.535, east=-122.494, south=37.700, north=37.748, periodic=True),
    # The Gate as three small domains, each started ~1-3 km from its spots by the 25 m SWAN nest, so the surf
    # model only carries waves the last stretch. Depth is capped at 40 m (the 14 s swell barely feels deeper
    # water, and the 100 m channel would otherwise force a tiny time step).
    "baker": dict(grid="surf_gate", nest="nest_gate", label="Land's End to Baker Beach", depth_cap=40.0,
                  west=-122.520, east=-122.478, south=37.776, north=37.812, sponge_east=200.0),
    "fort_point": dict(grid="surf_gate", nest="nest_gate", label="Fort Point", depth_cap=40.0,
                       west=-122.497, east=-122.466, south=37.800, north=37.823, sponge_east=200.0),
    "bonita_cronkite": dict(grid="surf_gate", nest="nest_cronkite", label="Point Bonita to Cronkite", depth_cap=40.0,
                            west=-122.565, east=-122.525, south=37.808, north=37.845),
    "marin_gate": dict(grid="surf_gate", nest="nest_gate", label="Point Bonita to Lime Point", depth_cap=40.0,
                       west=-122.527, east=-122.472, south=37.796, north=37.832, sponge_east=200.0),
}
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
    ap.add_argument("--regional", default="runs/swan", help="regional SWAN runs, for spots without a nest")
    ap.add_argument("--dx", type=float, default=None, help="grid spacing m (default: the spot's, 5 m)")
    ap.add_argument("--out", default="runs/funwave")
    ap.add_argument("--hs-scale", type=float, default=1.0, help="scale offshore Hs, e.g. 0.6 for a 6 ft day")
    ap.add_argument("--time", type=float, default=None, help="simulated seconds (default: crossing time + 300 s)")
    ap.add_argument("--steady", type=float, default=None, help="start of wave statistics, s (default time/3); "
                    "set past the swell's travel time across the domain")
    ap.add_argument("--procs", type=int, nargs=2, default=[2, 2], help="PX PY (MPI tiles)")
    a = ap.parse_args()

    sp = SPOTS[a.spot]
    DX = a.dx or sp.get("dx", 5.0)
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

    if sp.get("depth_cap"):
        depth = np.where(depth > sp["depth_cap"], sp["depth_cap"], depth)
    if sp.get("periodic"):  # blend the last 300 m at the north and south edges to the alongshore-mean profile
        prof = np.median(depth, axis=0)
        w = np.clip(np.minimum(y, y[-1] - y) / 300.0, 0, 1)[:, None]
        depth = w * depth + (1 - w) * prof[None, :]

    # wavemaker just past the west sponge; the strip around it is flattened to one depth (FUNWAVE's internal
    # wavemaker assumes constant depth along its line; deeper water is lifted to it), tapering back to the real seafloor over 400 m
    i_wk = int(round((SPONGE + 40) / DX))
    xc_wk = float(x[i_wk])
    wet = depth[:, i_wk] > 1.0
    dep_wk = float(np.median(depth[wet, i_wk]))
    # keep the wave source off reefs and coves along the line: shallow water under a strong oblique source
    # blows the model up, so limit it (Yc_WK, Ywidth_WK) to the longest stretch near dep_wk
    deep = depth[:, i_wk] >= 0.8 * dep_wk
    yc_wk, yw_wk = 0.0, None
    if deep.sum() < wet.sum():
        best, run0 = (0, 0), None
        for j, ok in enumerate(np.append(deep, False)):
            if ok and run0 is None:
                run0 = j
            elif not ok and run0 is not None:
                if j - run0 > best[1] - best[0]:
                    best = (run0, j)
                run0 = None
        lo, hi = best[0] * DX, (best[1] - 1) * DX
        yc_wk, yw_wk = (lo + hi) / 2.0, max(hi - lo - 300.0, 300.0)
    t = np.clip((x - (xc_wk + 150.0)) / 400.0, 0, 1)[None, :]
    # only deeper water is flattened down to dep_wk; shallower water and land stay put, so no walls appear
    # next to the shore (those blow the model up)
    flat = np.minimum(depth, dep_wk)
    depth = t * depth + (1 - t) * flat
    if a.time is None:  # long enough for the swell to cross the domain, then 5 min of statistics
        a.steady = a.steady or round((Lx - xc_wk) / 9.0 + 60.0, -1)
        a.time = a.steady + 300.0

    if sp["nest"]:
        nm = json.loads((g / f"grid_{sp['nest']}.json").read_text())
        sw = loadmat(pathlib.Path(a.swan_nest) / sp["nest"] / a.run / "out.mat")
    else:
        nm = json.loads((g / "grid_swan_regional.json").read_text())
        sw = loadmat(pathlib.Path(a.regional) / a.run / "out.mat")
    # sample inside the SWAN grid (the spot domain can poke past a nest edge; take the nearest edge value)
    line_lon = np.clip(LON[:, i_wk], nm["west"], nm["east"])
    line_lat = np.clip(LAT[:, i_wk], nm["south"], nm["north"])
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
Yc_WK = {yc_wk:.1f}
{'' if yw_wk is None else f'Ywidth_WK = {yw_wk:.1f}'}
FreqPeak = {1 / tp:.5f}
FreqMin = {max(0.03, 0.5 / tp):.4f}
FreqMax = {min(0.35, 2.5 / tp):.4f}
Hmo = {hs:.3f}
GammaTMA = 3.3
ThetaPeak = {theta:.2f}
Sigma_Theta = {spread:.1f}
PERIODIC = {"T" if sp.get("periodic") else "F"}
DIFFUSION_SPONGE = F
FRICTION_SPONGE = T
DIRECT_SPONGE = T
Csp = 0.0
CDsponge = 1.0
Sponge_west_width = {SPONGE}
Sponge_east_width = {sp.get("sponge_east", 0.0)}
Sponge_south_width = {0.0 if sp.get("periodic") else SPONGE}
Sponge_north_width = {0.0 if sp.get("periodic") else SPONGE}
Cd = 0.0025
CFL = 0.4
FroudeCap = 1.0
MinDepth = 0.05
VISCOSITY_BREAKING = T
Cbrk1 = 0.65
Cbrk2 = 0.35
T_INTV_mean = {a.time - (a.steady or a.time / 3) - 5:.1f}
STEADY_TIME = {(a.steady or a.time / 3):.1f}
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
    info = dict(spot=a.spot, label=sp["label"], run=a.run, M=M, N=N, dx=DX, west=sp["west"], south=sp["south"], east=float(lon[-1]),
                north=float(lat[-1]), lat0=lat0, water_level=wl, hs=hs, tp=tp, dir_from=dfrom, theta=theta,
                spread=spread, xc_wk=xc_wk, dep_wk=dep_wk, total_time=a.time)
    (rd / "setup.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
