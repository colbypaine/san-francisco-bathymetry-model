"""Merge NOAA CUDEM 1/9 arc-second topobathy tiles (and SFBOFS depths where CUDEM has gaps)
onto regular lon/lat grids used by the models and the web app.

Usage:
    python -m bathy.build_grids --raw data/raw --out data/processed

Inputs (see data/ingest/fetch_all.py):
    data/raw/cudem/ncei19_*.tif            NOAA NCEI CUDEM 1/9" topobathy, NAVD88, metres (+ up)
    data/raw/sfbofs/sfbofs.*.fields.*.nc   any one SFBOFS fields file (unstructured depths, h > 0 down)

Outputs (elevation in metres, positive up, NAVD88; float32 .npy + json metadata):
    data/processed/grid_<name>.npy / grid_<name>.json
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib

import numpy as np

GRIDS = {
    # Bird's-eye overview for the web app: Golden Gate, Bar, central Bay, Marin headlands, Ocean Beach.
    "overview": dict(west=-122.85, east=-122.25, south=37.55, north=38.00, res=1 / 1440),
    # Regional SWAN computational grid: offshore boundary beyond the SF Bar.
    "swan_regional": dict(west=-123.05, east=-122.35, south=37.55, north=37.95, res=1 / 720),
    # ~10 m (1/3 arc-second) close-up patches at the surf spots, for zooming in on the viewer
    "coast_ocean_beach": dict(west=-122.535, east=-122.498, south=37.745, north=37.790, res=1 / 10800),
    "coast_gate": dict(west=-122.500, east=-122.468, south=37.785, north=37.815, res=1 / 10800),
    "coast_cronkite": dict(west=-122.556, east=-122.528, south=37.822, north=37.840, res=1 / 10800),
    "coast_funston": dict(west=-122.522, east=-122.495, south=37.695, north=37.730, res=1 / 10800),
    # ~5 m (1/6 arc-second) grids from the native 3 m CUDEM for the phase-resolving surf model (models/funwave)
    "surf_ocean_beach": dict(west=-122.537, east=-122.500, south=37.746, north=37.781, res=1 / 21600),
    "surf_funston": dict(west=-122.537, east=-122.492, south=37.698, north=37.750, res=1 / 21600),
    "surf_lobos": dict(west=-122.545, east=-122.495, south=37.766, north=37.796, res=1 / 21600),
    "surf_gate": dict(west=-122.567, east=-122.466, south=37.774, north=37.847, res=1 / 21600),
    # ~25 m nested SWAN grids at the spots, driven by the regional SWAN runs (models/swan/run_nests.py)
    "nest_ocean_beach": dict(west=-122.560, east=-122.500, south=37.738, north=37.792, res=1 / 4320),
    "nest_gate": dict(west=-122.525, east=-122.465, south=37.778, north=37.822, res=1 / 4320),
    "nest_cronkite": dict(west=-122.575, east=-122.525, south=37.812, north=37.848, res=1 / 4320),
    "nest_funston": dict(west=-122.545, east=-122.493, south=37.690, north=37.735, res=1 / 4320),
}


def grid_coords(g: dict) -> tuple[np.ndarray, np.ndarray]:
    nx = int(round((g["east"] - g["west"]) / g["res"])) + 1
    ny = int(round((g["north"] - g["south"]) / g["res"])) + 1
    lon = np.linspace(g["west"], g["east"], nx)
    lat = np.linspace(g["south"], g["north"], ny)
    return lon, lat


def from_cudem(tiles: list[str], lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.warp import reproject

    res = lon[1] - lon[0]
    # cell-centred transform for a north-up array
    dst_transform = from_bounds(lon[0] - res / 2, lat[0] - res / 2, lon[-1] + res / 2, lat[-1] + res / 2,
                                len(lon), len(lat))
    out = np.full((len(lat), len(lon)), np.nan, dtype=np.float32)
    for t in tiles:
        with rasterio.open(t) as src:
            tmp = np.full_like(out, np.nan)
            reproject(
                source=rasterio.band(src, 1),
                destination=tmp,
                src_transform=src.transform,
                src_crs="EPSG:4269",  # tiles are NAD83 + NAVD88 (EPSG:5498); horizontal part only
                src_nodata=src.nodata,
                dst_transform=dst_transform,
                dst_crs="EPSG:4269",
                dst_nodata=np.nan,
                resampling=Resampling.average,
            )
            ok = np.isfinite(tmp)
            out[ok] = tmp[ok]
    return out[::-1]  # south-up (row 0 = southernmost latitude)


def fill_from_sfbofs(z: np.ndarray, lon: np.ndarray, lat: np.ndarray, sfbofs_file: str) -> np.ndarray:
    import netCDF4
    from scipy.interpolate import LinearNDInterpolator

    d = netCDF4.Dataset(sfbofs_file)
    nlon = np.asarray(d["lon"][:], dtype=float)
    nlon = np.where(nlon > 180, nlon - 360, nlon)
    nlat = np.asarray(d["lat"][:], dtype=float)
    h = np.asarray(d["h"][:], dtype=float)
    f = LinearNDInterpolator(np.c_[nlon, nlat], -h)
    gap = ~np.isfinite(z)
    LON, LAT = np.meshgrid(lon, lat)
    z = z.copy()
    z[gap] = f(LON[gap], LAT[gap])
    return z


def laplace_fill(z: np.ndarray, iters: int = 4000) -> np.ndarray:
    """Fill NaN cells by relaxing the Laplace equation (smooth surface that matches known edges).
    Used only for open shelf far offshore, where the seafloor is smooth and deep (50-90 m)."""
    gap = ~np.isfinite(z)
    if not gap.any():
        return z
    # Only deep shelf cells (< -40 m) act as fixed edges, so the coast and land do not pull
    # the offshore fill shallow; shallower known cells keep their own values afterwards.
    free = gap | (np.nan_to_num(z, nan=0.0) > -40.0)
    f = np.where(free, np.nanmean(z[~free]), z).astype(np.float64)
    for _ in range(iters):
        p = np.pad(f, 1, mode="edge")
        avg = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        f[free] = avg[free]
    out = z.copy()
    out[gap] = np.minimum(f[gap], -40.0)
    return out.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    raw, out = pathlib.Path(a.raw), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = sorted(glob.glob(str(raw / "cudem" / "ncei19_*.tif")))
    sfb = sorted(glob.glob(str(raw / "sfbofs" / "*.fields.*.nc")))
    if not tiles:
        raise SystemExit("no CUDEM tiles found; run python -m data.ingest.fetch_all first")

    for name, g in GRIDS.items():
        if a.only and name not in a.only:
            continue
        lon, lat = grid_coords(g)
        print(f"{name}: {len(lon)} x {len(lat)} cells at {g['res'] * 3600:.1f} arc-sec")
        z = from_cudem(tiles, lon, lat)
        if sfb:
            z = fill_from_sfbofs(z, lon, lat, sfb[0])
        still = ~np.isfinite(z)
        if still.any():
            print(f"  {still.mean():.1%} offshore cells outside CUDEM and SFBOFS -> smooth Laplace fill")
            z = laplace_fill(z)
        np.save(out / f"grid_{name}.npy", z.astype(np.float32))
        meta = dict(name=name, **g, nx=len(lon), ny=len(lat), row0="south", datum="NAVD88", units="m, positive up",
                    sources=["NOAA NCEI CUDEM 1/9 arc-second topobathy (2022/2025)", "NOAA SFBOFS model depths (gap fill)"])
        (out / f"grid_{name}.json").write_text(json.dumps(meta, indent=2))
        print(f"  elevation range {np.nanmin(z):.1f} to {np.nanmax(z):.1f} m")


if __name__ == "__main__":
    main()
