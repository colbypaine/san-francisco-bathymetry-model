"""Turn NOAA SFBOFS hourly output into depth-averaged current fields on regular grids.

Usage:
    python -m pipeline.currents --sfbofs data/raw/sfbofs --grids data/processed --out data/processed

Writes data/processed/currents_<grid>.npz with
    u, v   : (nt, ny, nx) depth-averaged east/north current, m/s (0 on land / outside the model)
    zeta   : (nt, ny, nx) water level above MSL, m
    times  : ISO strings (UTC)
    gate   : dict with the Golden Gate time series used to pick tide states
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib

import numpy as np

GATE = (-122.4783, 37.8190)  # mid-span under the Golden Gate Bridge


def load_frames(files: list[str]):
    import netCDF4

    d0 = netCDF4.Dataset(files[0])
    lonc = np.asarray(d0["lonc"][:], float)
    lonc = np.where(lonc > 180, lonc - 360, lonc)
    latc = np.asarray(d0["latc"][:], float)
    lon = np.asarray(d0["lon"][:], float)
    lon = np.where(lon > 180, lon - 360, lon)
    lat = np.asarray(d0["lat"][:], float)
    U, V, Z, T = [], [], [], []
    for f in files:
        d = netCDF4.Dataset(f)
        # uniform sigma layers -> plain mean over layers is the depth average
        U.append(np.asarray(d["u"][0], float).mean(axis=0))
        V.append(np.asarray(d["v"][0], float).mean(axis=0))
        Z.append(np.asarray(d["zeta"][0], float))
        T.append(d["Times"][0].tobytes().decode().strip()[:19] + "Z")
        d.close()
    return (lonc, latc, np.array(U), np.array(V)), (lon, lat, np.array(Z)), T


def interp_weights(px: np.ndarray, py: np.ndarray, gx: np.ndarray, gy: np.ndarray):
    """Barycentric weights of grid points in a Delaunay triangulation of scattered points."""
    from scipy.spatial import Delaunay

    tri = Delaunay(np.c_[px, py])
    q = np.c_[gx.ravel(), gy.ravel()]
    s = tri.find_simplex(q)
    verts = tri.simplices[s]
    T = tri.transform[s]
    b = np.einsum("nij,nj->ni", T[:, :2], q - T[:, 2])
    w = np.c_[b, 1 - b.sum(axis=1)]
    w[s < 0] = 0
    return verts, w, s >= 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sfbofs", default="data/raw/sfbofs")
    ap.add_argument("--grids", default="data/processed")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--stride", type=int, default=3, help="take every Nth cell of the overview grid")
    a = ap.parse_args()
    files = sorted(glob.glob(str(pathlib.Path(a.sfbofs) / "*.fields.f*.nc")))
    print(f"{len(files)} SFBOFS frames")
    (lonc, latc, U, V), (lon, lat, Z), times = load_frames(files)

    for name, stride in (("overview", a.stride), ("swan_regional", 1)):
        meta = json.loads((pathlib.Path(a.grids) / f"grid_{name}.json").read_text())
        elev = np.load(pathlib.Path(a.grids) / f"grid_{name}.npy")
        gx = np.linspace(meta["west"], meta["east"], meta["nx"])[::stride]
        gy = np.linspace(meta["south"], meta["north"], meta["ny"])[::stride]
        GX, GY = np.meshgrid(gx, gy)
        wet = elev[::stride, ::stride] < 0
        vc, wc, inc = interp_weights(lonc, latc, GX, GY)
        vn, wn, inn = interp_weights(lon, lat, GX, GY)
        shape = GX.shape
        u = np.einsum("tnk,nk->tn", U[:, vc], wc).reshape(-1, *shape)
        v = np.einsum("tnk,nk->tn", V[:, vc], wc).reshape(-1, *shape)
        z = np.einsum("tnk,nk->tn", Z[:, vn], wn).reshape(-1, *shape)
        mask = (wet & inc.reshape(shape))[None]
        u, v = np.where(mask, u, 0.0), np.where(mask, v, 0.0)
        z = np.where((wet & inn.reshape(shape))[None], z, 0.0)
        # Golden Gate series (nearest grid cell)
        j, i = np.abs(gy - GATE[1]).argmin(), np.abs(gx - GATE[0]).argmin()
        along = u[:, j, i] * np.cos(np.radians(-15)) + v[:, j, i] * np.sin(np.radians(-15))  # +east (into the Bay) = flood
        gate = dict(lon=float(gx[i]), lat=float(gy[j]), speed=np.hypot(u[:, j, i], v[:, j, i]).round(3).tolist(),
                    flood_positive=along.round(3).tolist(), zeta=z[:, j, i].round(3).tolist())
        np.savez_compressed(pathlib.Path(a.out) / f"currents_{name}.npz", u=u.astype(np.float32),
                            v=v.astype(np.float32), zeta=z.astype(np.float32), lon=gx, lat=gy,
                            times=np.array(times), gate=json.dumps(gate))
        print(f"{name}: {u.shape}, max speed {np.hypot(u, v).max():.2f} m/s; "
              f"gate flood max {along.max():.2f}, ebb max {-along.min():.2f} m/s")


if __name__ == "__main__":
    main()
