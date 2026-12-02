# San Francisco Bathymetry Model

A physically based 3D model of San Francisco Bay, the Golden Gate, the SF Bar (Potato Patch) and the outer coast, built to show how swells travel across the bathymetry and how they break at each surf spot.

**Plan:** [Technical plan (Claude Doc)](https://claude.ai/artifact/Vx5Yz1fdVDiBGjBWiNKUT3)

## What it does

- **Bay overview:** 3D seafloor, tidal ebb and flood currents over a tide cycle, swell height and refraction across the Bar.
- **Spot view:** live simulated waves at each spot, with breaker height, peel angle, breaker type (Iribarren number), hollowness, closeout index and rip currents.
- **Compare:** one swell at every spot, or different swells / tides at one spot.
- **Wave lab:** a 3D close-up of a wave shoaling, pitching and throwing.
- **Replay:** load real buoy, tide and wind data for any past date.

Controls: swell height, period and direction (plus a second swell), tide, wind, and Ocean Beach sandbar state.

## Spots

| Spot | Priority zones |
| --- | --- |
| Ocean Beach | Middle Beach (Moraga to Ortega), Judah to Kirkham, in front of the Beach Chalet |
| Kelly's Cove | North end, Seal Rocks / Point Lobos shelter |
| Baker Beach | |
| Fort Point | |
| Cronkite (Rodeo Beach) | |

Later: Mavericks, Bolinas. Spot definitions live in [`config/spots.yaml`](config/spots.yaml).

## How it works

Heavy physics runs offline, the browser blends the stored results live:

1. `data/` downloads bathymetry, tides, currents, buoys and wind.
2. `bathy/` merges the elevation models into one seafloor grid.
3. `models/tides/` runs Bay tides and currents (Delft3D FM).
4. `models/swan/` runs swell across the Bar with currents (SWAN).
5. `models/spots/` runs the surf zone at each spot (GPU Boussinesq, checked with FUNWAVE-TVD).
6. `models/cfd/` runs 3D breaking close-ups for a few hero waves.
7. `pipeline/` packs results into Zarr and fits per-spot emulators.
8. `web/` is the Vite + React + Three.js (WebGPU) app.

## Live preview

[SF Bay Seafloor viewer](https://claude.ai/artifact/XHaT2187GxzcNa2TDXP6RM): real NOAA topobathy, real NOAA SFBOFS tidal currents, and SWAN swell runs across the SF Bar.

## Getting started (macOS, Apple Silicon)

Full step-by-step commands: [docs/run-on-mac.md](docs/run-on-mac.md). Short version:

```bash
# Python side
brew install python@3.12 gdal netcdf
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# Pull the core datasets into ./data/raw (a few GB)
python -m data.ingest.fetch_all --dest data/raw
```

Raw data is never committed; `data/sources.yaml` records exactly what was fetched and from where.

## Status

- Done: data ingest from NOAA open data on AWS, merged seafloor grids, SFBOFS currents, SWAN regional runs, 3D Bay viewer.
- Next: full SWAN scenario set on the M4, finer 25 m grids in front of each spot, surf-zone wave runs.

## License

MIT for code. Each dataset keeps its own license (most are US government public domain); see `data/sources.yaml`.
