"""Download the core Phase 0 datasets.

Usage:
    python -m data.ingest.fetch_all --dest data/raw [--start 2025-12-01 --end 2025-12-31]
"""
from __future__ import annotations

import argparse
import datetime as dt
import pathlib

import requests

COOPS = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
NCEI_SF_DEM = "https://www.ngdc.noaa.gov/thredds/fileServer/regional/san_francisco_13_navd88_2010.nc"
CDIP_029_ERDDAP = "https://erddap.cencoos.org/erddap/tabledap/edu_ucsd_cdip_029.csv"
UA = {"User-Agent": "sf-bathymetry-model/0.0.1"}


def download(url: str, out: pathlib.Path, params: dict | None = None) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"skip  {out}")
        return
    print(f"get   {url}")
    with requests.get(url, params=params, headers=UA, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(out, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    print(f"saved {out}")


def coops(product: str, station: str, start: dt.date, end: dt.date, out: pathlib.Path, **extra) -> None:
    params = {
        "product": product,
        "station": station,
        "begin_date": start.strftime("%Y%m%d"),
        "end_date": end.strftime("%Y%m%d"),
        "time_zone": "gmt",
        "units": "metric",
        "format": "csv",
        "application": "sf-bathymetry-model",
        **extra,
    }
    download(COOPS, out, params)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/raw")
    ap.add_argument("--start", default=None, help="YYYY-MM-DD, default 30 days ago")
    ap.add_argument("--end", default=None, help="YYYY-MM-DD, default today")
    a = ap.parse_args()

    dest = pathlib.Path(a.dest)
    end = dt.date.fromisoformat(a.end) if a.end else dt.date.today()
    start = dt.date.fromisoformat(a.start) if a.start else end - dt.timedelta(days=30)

    # Bathymetry
    download(NCEI_SF_DEM, dest / "bathy" / "ncei_san_francisco_13_navd88_2010.nc")
    print("note  USGS DS 781 2 m multibeam: download the GeoTIFF zip from")
    print("      https://pubs.usgs.gov/ds/781/OffshoreSanFrancisco/data_catalog_OffshoreSanFrancisco.html")

    # Tides and currents (CO-OPS API is limited to ~31 days per request for 6-min data)
    coops("water_level", "9414290", start, end, dest / "tides" / f"9414290_{start}_{end}.csv", datum="MLLW")
    coops("predictions", "9414290", start, end, dest / "tides" / f"9414290_pred_{start}_{end}.csv", datum="MLLW")
    for st in ("SFB1201", "SFB1203"):
        coops("currents_predictions", st, start, end, dest / "currents" / f"{st}_pred_{start}_{end}.csv", interval="6")

    # Offshore waves: CDIP 029 Point Reyes via CeNCOOS ERDDAP
    q = f"?&time>={start}T00:00:00Z&time<={end}T23:59:59Z"
    download(CDIP_029_ERDDAP + q, dest / "waves" / f"cdip029_{start}_{end}.csv")


if __name__ == "__main__":
    main()
