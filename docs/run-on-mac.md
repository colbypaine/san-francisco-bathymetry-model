# Running the pipeline on an Apple Silicon Mac (M4, 24 GB)

Everything here runs on the M4. SWAN is the slow step: about 6 minutes per scenario on 4 cores,
so 8 to 10 performance + efficiency cores should land around 3 to 5 minutes per run.

## 1. One-time setup (about 10 minutes)

```bash
# micromamba (a small conda) for SWAN and the geospatial Python stack
brew install micromamba
micromamba shell init -s zsh -r ~/micromamba && exec zsh

# Python tools (native arm64)
micromamba create -y -n sfbay -c conda-forge python=3.12 numpy scipy xarray netcdf4 rasterio matplotlib requests pyyaml zarr pandas

# SWAN 41.51. conda-forge ships an Intel macOS build, which runs on Apple Silicon through Rosetta 2.
softwareupdate --install-rosetta --agree-to-license   # once, if Rosetta is not installed yet
micromamba create -y -n swan --platform osx-64 -c conda-forge swan

git clone https://github.com/colbypaine/san-francisco-bathymetry-model
cd san-francisco-bathymetry-model
```

## 2. Data (about 3 GB, 5 to 15 minutes)

```bash
micromamba activate sfbay
python -m data.ingest.fetch_all --dest data/raw --sfbofs-day 2026-12-01
```

This pulls NOAA CUDEM 1/9 arc-second topobathy tiles and one day of NOAA SFBOFS currents from
NOAA's open-data buckets on AWS, plus tide, current-prediction and Point Reyes buoy CSVs.
Pick a spring-tide day for `--sfbofs-day` to see the strongest ebb and flood.

## 3. Grids, currents, swell runs, web data

```bash
python -m bathy.build_grids --raw data/raw --out data/processed
python -m pipeline.currents --sfbofs data/raw/sfbofs --grids data/processed --out data/processed

# SWAN: put the swan env's binaries on PATH just for this step
PATH="$HOME/micromamba/envs/swan/bin:$PATH" \
python -m models.swan.run_scenarios --grids data/processed --out runs/swan \
  --tides ebb slack flood --dirs 230 250 270 290 310 --periods 10 12 14 16 18 20 --mpi 8

# ~25 m nested grids at Ocean Beach, the Gate (Baker, Fort Point) and Cronkite, driven by the runs above.
# One process per run, several at once: about 2 min (Cronkite) to 7 min (Ocean Beach) per run per core.
PATH="$HOME/micromamba/envs/swan/bin:$PATH" \
python -m models.swan.run_nests --grids data/processed --regional runs/swan --out runs/swan_nest --jobs 8

python -m pipeline.pack_web --processed data/processed --swan runs/swan --swan-nest runs/swan_nest --out web/public/data
```

That full SWAN set is 3 x 5 x 6 = 90 runs, roughly 5 to 7 hours, plus about 2 hours for the nests: start it before bed.
Runs that already finished are skipped, so you can stop and restart any time.

## 3b. Ocean Beach sandbars (optional, improves the surf zone)

```bash
pip install "laspy[lazrs]" pyproj requests
python -m data.ingest.fetch_sandbars discover        # lidar surveys over OB + USGS sonar surveys on ScienceBase
```

Lidar (NOAA Digital Coast, on AWS) only sees down to about 5 m in OB's murky surf, and the newest
CUDEM already includes it, so it adds little. The bars that matter come from the USGS sonar surveys
that `discover` lists. Download one of those (CSV/XYZ of x, y, z in NAVD88), then:

```bash
python -m data.ingest.fetch_sandbars xyz --name usgs_2024 --epsg 26910 path/to/survey.csv  # drop --epsg if lon/lat
python -m bathy.apply_bars --processed data/processed --ids usgs_2024
# re-run the Ocean Beach nest so the swell sees the new bars
rm -rf runs/swan_nest/nest_ocean_beach
PATH="$HOME/micromamba/envs/swan/bin:$PATH" python -m models.swan.run_nests --grids data/processed --regional runs/swan --out runs/swan_nest --nests nest_ocean_beach --jobs 8
python -m pipeline.pack_web --processed data/processed --swan runs/swan --swan-nest runs/swan_nest --out web/public/data
```

## 3c. 5 m surf-zone wave model (FUNWAVE-TVD, about 40 min per case on 8 cores)

```bash
# one-time: compile FUNWAVE-TVD (open source, University of Delaware)
micromamba create -y -n fw -c conda-forge gfortran openmpi-mpifort make
git clone --depth 1 https://github.com/fengyanshi/FUNWAVE-TVD.git ~/funwave
cd ~/funwave && micromamba run -n fw make COMPILER=gnu WORK_DIR=build && cd -   # serial make: -j breaks module order

# set up and run one case (any regional run id), then pack it for the viewer
python -m models.funwave.setup_spot --spot ocean_beach --run ebb_d290_t14_h3 --time 600 --procs 4 2 \
  --grids data/processed --swan-nest runs/swan_nest --out runs/funwave
cd runs/funwave/ocean_beach/ebb_d290_t14_h3 && mkdir -p output && \
  micromamba run -n fw mpirun -np 8 ~/funwave/build/funwave--mpif90-parallel-single input.txt && cd -
python -m pipeline.pack_web --processed data/processed --swan runs/swan --swan-nest runs/swan_nest --funwave runs/funwave --out web/public/data
```

Long domains (the Gate) run in restartable segments, so sleep or a restart doesn't lose the run:

```bash
python -m models.funwave.setup_spot --spot gate --run ebb_d290_t14_h3 --time 1300 --steady 750 --procs 4 2 \
  --grids data/processed --regional runs/swan --out runs/funwave          # add --dx 5 for full detail (~4x longer)
micromamba run -n fw python -m models.funwave.run_segments runs/funwave/gate/ebb_d290_t14_h3 \
  --ends 375 750 1300 --exe ~/funwave/build/funwave--mpif90-parallel-single --np 8
```

`--hs-scale 0.6` turns the 10 ft scenario into a 6 ft day. Run apply_bars (3b) first to put real sandbars under it.

## 4. View it

```bash
cd web/public && python -m http.server 8000
# open http://localhost:8000
```

## Notes

- If `swanrun -mpi` complains about running as root or about slots, use `--mpi 1` (slower but always works)
  or `export OMPI_MCA_rmaps_base_oversubscribe=1`.
- Nothing here needs an NVIDIA GPU. The 3D breaking-wave close-ups are on hold until we decide to rent one.
