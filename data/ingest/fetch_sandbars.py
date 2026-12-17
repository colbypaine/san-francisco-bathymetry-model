"""Find and grid recent topobathy lidar of the Ocean Beach sandbars (NOAA Digital Coast, AWS open data).

Usage:
    python -m data.ingest.fetch_sandbars discover                 # list surveys that cover Ocean Beach
    python -m data.ingest.fetch_sandbars grid --ids 10216 9999    # download + grid the chosen surveys
    python -m data.ingest.fetch_sandbars grid --newest 2          # or just take the newest two
    python -m data.ingest.fetch_sandbars xyz --name usgs2023 --epsg 26910 survey.csv   # a USGS sonar survey

Every lidar survey NOAA's Office for Coastal Management hosts (USACE NCMP topobathy, USGS, CA coastal
flights...) is in s3://noaa-nos-coastal-lidar-pds/laz/geoid18/<id>/ as cloud-optimised LAZ in NAVD88 with a
STAC catalogue. `discover` reads every catalogue and keeps the surveys whose footprint covers Ocean Beach.
`grid` downloads the tiles over the beach and surf zone, keeps ground and bathymetry returns
(ASPRS classes 2, 29, 40) and averages them onto a ~5 m lon/lat grid:

    data/raw/lidar/<id>/*.laz
    data/processed/bars_<id>.npy / .json     elevation m NAVD88 (+ up), NaN where no returns, row 0 = south

bathy/apply_bars.py then burns the bars into the Ocean Beach close-up and nest grids.
Lidar only reaches ~5 m depth in Ocean Beach's murky surf (inner bar and beach face). The outer bar needs the
USGS sonar surveys that `discover` also lists from ScienceBase.
Needs: pip install "laspy[lazrs]" pyproj requests
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

BUCKET = "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com"
# Ocean Beach from Sloat to the Cliff House, out past the outer bar (~1.5 km offshore)
OB = dict(west=-122.535, east=-122.498, south=37.735, north=37.790)
RES = 1 / 21600  # ~5 m
KEEP = (2, 29, 40)  # ground, submerged topography (old code), bathymetric bottom


def _get(url: str, **kw):
    import requests

    r = requests.get(url, timeout=60, **kw)
    r.raise_for_status()
    return r


def list_ids() -> list[str]:
    ids, token = [], None
    while True:
        q = f"{BUCKET}/?list-type=2&prefix=laz/geoid18/&delimiter=/" + (f"&continuation-token={token}" if token else "")
        x = _get(q).text
        ids += re.findall(r"<Prefix>laz/geoid18/(\d+)/</Prefix>", x)
        m = re.search(r"<NextContinuationToken>([^<]+)", x)
        if not m:
            return ids
        import urllib.parse

        token = urllib.parse.quote(m.group(1), safe="")


def overlaps(b, box=OB) -> bool:
    return not (b[2] < box["west"] or b[0] > box["east"] or b[3] < box["south"] or b[1] > box["north"])


def collection(i: str):
    try:
        c = _get(f"{BUCKET}/laz/geoid18/{i}/stac/collection.json").json()
    except Exception:
        return None
    bb = c.get("extent", {}).get("spatial", {}).get("bbox", [[]])[0]
    if len(bb) >= 4 and len(bb) == 6:
        bb = [bb[0], bb[1], bb[3], bb[4]]
    if len(bb) != 4 or not overlaps(bb):
        return None
    title = next((l.get("title") for l in c.get("links", []) if l.get("rel") == "root"), None) or c.get("title", "")
    t = c.get("extent", {}).get("temporal", {}).get("interval", [[None, None]])[0]
    return dict(id=i, title=title, start=t[0], end=t[1], bbox=bb,
                topobathy=bool(re.search(r"topo.?bathy|bathy|NCMP|CZMIL|USACE", title + c.get("description", ""), re.I)))


def usgs_surveys() -> None:
    """USGS Pacific Coastal and Marine Science Center has surveyed the Ocean Beach surf zone by
    personal watercraft + sonar for years; those data releases live on ScienceBase (not on AWS)."""
    try:
        r = _get("https://www.sciencebase.gov/catalog/items", params=dict(
            q="Ocean Beach San Francisco bathymetry", format="json", max=25, fields="title,link,dates"))
        items = r.json().get("items", [])
    except Exception as e:  # noqa: BLE001
        print(f"(ScienceBase not reachable from here: {e})")
        return
    print("\nUSGS surf-zone surveys on ScienceBase (sonar reaches the outer bar, lidar does not):")
    for it in items:
        print(f"  {it.get('title')}\n    {it.get('link', {}).get('url', '')}")


def discover(raw: pathlib.Path) -> list[dict]:
    ids = list_ids()
    print(f"{len(ids)} lidar surveys in the NOAA bucket; reading their catalogues...")
    with ThreadPoolExecutor(32) as ex:
        hits = [c for c in ex.map(collection, ids) if c]
    hits.sort(key=lambda c: c["start"] or "", reverse=True)
    (raw / "lidar").mkdir(parents=True, exist_ok=True)
    (raw / "lidar" / "catalog.json").write_text(json.dumps(hits, indent=2))
    for c in hits:
        print(f"{c['id']:>6}  {(c['start'] or '')[:10]}  {'TOPOBATHY ' if c['topobathy'] else 'topo only '} {c['title']}")
    usgs_surveys()
    return hits


def tiles(i: str) -> list[tuple[str, int | None]]:
    idx = _get(f"{BUCKET}/?list-type=2&prefix=laz/geoid18/{i}/stac/").text
    out = []
    for key in re.findall(r"<Key>([^<]*item_collection[^<]*\.json)</Key>", idx):
        fc = _get(f"{BUCKET}/{key}").json()
        for f in fc.get("features", []):
            b = f["bbox"]
            b = [b[0], b[1], b[3], b[4]] if len(b) == 6 else b
            if not overlaps(b):
                continue
            href = next((a["href"] for a in f["assets"].values() if a["href"].endswith(".laz")), None)
            if href:
                if not href.startswith("http"):
                    href = f"{BUCKET}/laz/geoid18/{i}/{href.lstrip('./')}"
                out.append((href, f["properties"].get("proj:epsg")))
    return out


def grid(i: str, raw: pathlib.Path, out: pathlib.Path) -> None:
    import laspy
    from pyproj import Transformer

    d = raw / "lidar" / i
    d.mkdir(parents=True, exist_ok=True)
    nx = int(round((OB["east"] - OB["west"]) / RES)) + 1
    ny = int(round((OB["north"] - OB["south"]) / RES)) + 1
    s, n = np.zeros(ny * nx), np.zeros(ny * nx)
    tl = tiles(i)
    print(f"survey {i}: {len(tl)} tiles over Ocean Beach")
    for href, epsg in tl:
        f = d / href.rsplit("/", 1)[-1]
        if not f.exists():
            with _get(href, stream=True) as r, open(f, "wb") as w:
                for chunk in r.iter_content(1 << 20):
                    w.write(chunk)
        las = laspy.read(f)
        keep = np.isin(np.asarray(las.classification), KEEP)
        if not keep.any():
            continue
        crs = las.header.parse_crs()
        src = crs if crs is not None else f"EPSG:{epsg}"
        lon, lat = Transformer.from_crs(src, "EPSG:4269", always_xy=True).transform(np.asarray(las.x)[keep], np.asarray(las.y)[keep])
        z = np.asarray(las.z)[keep]
        ii = np.round((lon - OB["west"]) / RES).astype(int)
        jj = np.round((lat - OB["south"]) / RES).astype(int)
        ok = (ii >= 0) & (ii < nx) & (jj >= 0) & (jj < ny) & (z > -40) & (z < 100)
        k = jj[ok] * nx + ii[ok]
        np.add.at(s, k, z[ok])
        np.add.at(n, k, 1)
        print(f"  {f.name}: {ok.sum():,} ground/bathy returns")
    zg = np.where(n > 0, s / np.maximum(n, 1), np.nan).reshape(ny, nx).astype(np.float32)
    cat = json.loads((raw / "lidar" / "catalog.json").read_text()) if (raw / "lidar" / "catalog.json").exists() else []
    info = next((c for c in cat if c["id"] == i), {"id": i})
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"bars_{i}.npy", zg)
    (out / f"bars_{i}.json").write_text(json.dumps(dict(name=f"bars_{i}", **OB, res=RES, nx=nx, ny=ny, row0="south",
                                                       datum="NAVD88", units="m, positive up", survey=info), indent=2))
    wet = np.isfinite(zg) & (zg < 0)
    print(f"  -> bars_{i}.npy: {np.isfinite(zg).mean():.0%} covered, {wet.sum():,} underwater cells, "
          f"deepest {np.nanmin(zg):.1f} m")


def save(name: str, zg: np.ndarray, info: dict, out: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ny, nx = zg.shape
    np.save(out / f"bars_{name}.npy", zg)
    (out / f"bars_{name}.json").write_text(json.dumps(dict(name=f"bars_{name}", **OB, res=RES, nx=nx, ny=ny, row0="south",
                                                          datum="NAVD88", units="m, positive up", survey=info), indent=2))


def xyz(files: list[str], name: str, epsg: int | None, out: pathlib.Path) -> None:
    """Grid point surveys (CSV/TXT columns x, y, z; lon/lat unless --epsg; z NAVD88 m, + up)."""
    from pyproj import Transformer

    nx = int(round((OB["east"] - OB["west"]) / RES)) + 1
    ny = int(round((OB["north"] - OB["south"]) / RES)) + 1
    s, n = np.zeros(ny * nx), np.zeros(ny * nx)
    for fn in files:
        d = np.genfromtxt(fn, delimiter="," if fn.endswith(".csv") else None, usecols=(0, 1, 2), skip_header=0, invalid_raise=False)
        d = d[np.isfinite(d).all(1)]
        x, y, z = d.T
        if epsg:
            x, y = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4269", always_xy=True).transform(x, y)
        ii = np.round((x - OB["west"]) / RES).astype(int)
        jj = np.round((y - OB["south"]) / RES).astype(int)
        ok = (ii >= 0) & (ii < nx) & (jj >= 0) & (jj < ny)
        np.add.at(s, jj[ok] * nx + ii[ok], z[ok])
        np.add.at(n, jj[ok] * nx + ii[ok], 1)
        print(f"{fn}: {ok.sum():,} points over Ocean Beach")
    zg = np.where(n > 0, s / np.maximum(n, 1), np.nan).reshape(ny, nx).astype(np.float32)
    save(name, zg, dict(id=name, title=f"point survey {name}", files=files), out)
    print(f"-> bars_{name}.npy: {np.isfinite(zg).mean():.0%} covered, deepest {np.nanmin(zg):.1f} m")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["discover", "grid", "xyz"])
    ap.add_argument("files", nargs="*", help="xyz: survey point files")
    ap.add_argument("--name", default="survey")
    ap.add_argument("--epsg", type=int, default=None, help="xyz: CRS of x/y, e.g. 26910 for UTM 10N")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--newest", type=int, default=2, help="with no --ids: grid this many newest topobathy surveys")
    a = ap.parse_args()
    raw, out = pathlib.Path(a.raw), pathlib.Path(a.out)
    if a.cmd == "discover":
        discover(raw)
        return
    if a.cmd == "xyz":
        xyz(a.files, a.name, a.epsg, out)
        return
    ids = a.ids
    if not ids:
        catf = raw / "lidar" / "catalog.json"
        cat = json.loads(catf.read_text()) if catf.exists() else discover(raw)
        ids = [c["id"] for c in cat if c["topobathy"]][: a.newest] or [c["id"] for c in cat][: a.newest]
    for i in ids:
        grid(i, raw, out)


if __name__ == "__main__":
    main()
