"""Real geography for the planner: a 1-mile grid over Broward and Miami-Dade built from public Census data.

  * ZIP centers: Census Gazetteer ZCTA internal points (2024).
  * Water: TIGERweb Areal Hydrography (ocean, Biscayne Bay, lakes, big canals) larger than about 0.1 square mile.
  * Bridges and causeways: TIGERweb primary and secondary roads. A mostly-water cell that a major road crosses
    stays passable, so Miami Beach is reachable over the real causeways.
Outputs (data/public/): county_grid.csv (1 = water, 0 = land), grid_meta.json, zip_cells.csv, zcta_centroids.csv.
Rows run north to south and columns west to east; one cell is about one mile on a side.
"""
import io
import json
import math
import zipfile

import numpy as np
import pandas as pd
import requests
from fhir_common import ROOT, ZIPS
from shapely.geometry import box, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

PUB = ROOT / "data" / "public"
LAT_N, LAT_S, LON_W = 26.24, 25.42, -80.58
DLAT = 1 / 69.0                                     # one mile north-south
DLON = 1 / (69.17 * math.cos(math.radians(25.81)))  # one mile east-west at the area's middle latitude
ROWS = int(round((LAT_N - LAT_S) / DLAT))
COLS = 30
LON_E = LON_W + COLS * DLON
BBOX = f"{LON_W},{LAT_S},{LON_E},{LAT_N}"
TIGER = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb"
GAZ = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2024_Gazetteer/2024_Gaz_zcta_national.zip"

AREA_NAMES = {"33309": "Fort Lauderdale", "33317": "Plantation", "33024": "Hollywood", "33025": "Miramar",
              "33027": "Pembroke Pines", "33029": "Pembroke Pines West", "33015": "Miami Gardens",
              "33014": "Hialeah Gardens", "33012": "Hialeah", "33135": "Little Havana", "33139": "Miami Beach",
              "33155": "Westchester", "33156": "Pinecrest", "33176": "Kendall", "33186": "The Hammocks",
              "33030": "Homestead"}


def cell_of(lat, lon):
    """(row, col) of a point, clipped to the grid."""
    r = int((LAT_N - lat) / DLAT)
    c = int((lon - LON_W) / DLON)
    return min(max(r, 0), ROWS - 1), min(max(c, 0), COLS - 1)


def cell_box(r, c):
    return box(LON_W + c * DLON, LAT_N - (r + 1) * DLAT, LON_W + (c + 1) * DLON, LAT_N - r * DLAT)


def tiger(layer_path, where, fields):
    """All features of a TIGERweb layer inside the box, as GeoJSON features (paged)."""
    out, offset = [], 0
    while True:
        p = {"geometry": BBOX, "geometryType": "esriGeometryEnvelope", "inSR": 4326, "outSR": 4326,
             "spatialRel": "esriSpatialRelIntersects", "where": where, "outFields": fields, "f": "geojson",
             "resultOffset": offset, "resultRecordCount": 1000}
        b = requests.get(f"{TIGER}/{layer_path}/query", params=p, timeout=120).json()
        feats = b.get("features", [])
        out += feats
        if len(feats) < 1000:
            return out
        offset += 1000


def zcta_centroids():
    raw = requests.get(GAZ, timeout=120).content
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name = [n for n in z.namelist() if n.endswith(".txt")][0]
        g = pd.read_csv(z.open(name), sep="\t", dtype={"GEOID": str})
    g.columns = [c.strip() for c in g.columns]
    g = g[g["GEOID"].isin(ZIPS)][["GEOID", "INTPTLAT", "INTPTLONG", "ALAND_SQMI"]]
    return g.rename(columns={"GEOID": "zip", "INTPTLAT": "lat", "INTPTLONG": "lon", "ALAND_SQMI": "land_sq_mi"})


def build():
    PUB.mkdir(parents=True, exist_ok=True)
    water = tiger("Hydro/MapServer/1", "AREAWATER > 250000", "NAME,MTFCC,AREAWATER")
    roads = tiger("Transportation/MapServer/2", "1=1", "NAME,MTFCC") + \
        tiger("Transportation/MapServer/6", "1=1", "NAME,MTFCC")
    print(f"water polygons {len(water)}, major road pieces {len(roads)}")
    wgeom = unary_union([shape(f["geometry"]).buffer(0) for f in water if f.get("geometry")])
    rgeoms = [shape(f["geometry"]) for f in roads if f.get("geometry")]
    rtree = STRtree(rgeoms)

    grid = np.zeros((ROWS, COLS), dtype=int)
    for r in range(ROWS):
        for c in range(COLS):
            b = cell_box(r, c)
            if wgeom.intersection(b).area / b.area > 0.5:
                crossed = any(rgeoms[i].intersects(b) for i in rtree.query(b))
                grid[r, c] = 0 if crossed else 1
    pd.DataFrame(grid).to_csv(PUB / "county_grid.csv", header=False, index=False)

    z = zcta_centroids()
    z.to_csv(PUB / "zcta_centroids.csv", index=False)
    cells = []
    for _, row in z.iterrows():
        r, c = cell_of(row["lat"], row["lon"])
        if grid[r, c]:                                   # a ZIP center on water: step to the nearest land cell
            land = np.argwhere(grid == 0)
            r, c = map(int, land[np.argmin(((land - [r, c]) ** 2).sum(1))])
        cells.append({"zip": row["zip"], "row": r, "col": c, "area": AREA_NAMES[row["zip"]]})
    zc = pd.DataFrame(cells).set_index("zip").loc[ZIPS].reset_index()
    zc.to_csv(PUB / "zip_cells.csv", index=False)
    meta = {"rows": ROWS, "cols": COLS, "lat_north": LAT_N, "lat_south": LAT_S, "lon_west": LON_W, "lon_east": LON_E,
            "cell_deg_lat": DLAT, "cell_deg_lon": DLON, "cell_miles": 1.0, "water_cells": int(grid.sum()),
            "sources": {"zip_centers": GAZ, "water": f"{TIGER}/Hydro/MapServer/1 (AREAWATER > 250,000 m2)",
                        "bridges": f"{TIGER}/Transportation/MapServer/2 and /6 (primary and secondary roads)"}}
    (PUB / "grid_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"grid {ROWS} x {COLS}, water cells {grid.sum()}")
    print(zc.to_string(index=False))
    return grid, zc


# the big drainage canals that flood first in a heavy rain (TIGER linear hydrography names)
CANALS = {"Miami Cnl": "Miami Canal (C-6)", "Tamiami Cnl": "Tamiami Canal (C-4)", "Snake Creek Cnl": "Snake Creek Canal (C-9)",
          "South New River Cnl": "South New River Canal (C-11)", "S New River Cnl": "South New River Canal (C-11)",
          "Dania Cut Off Cnl": "Dania Cut-Off Canal", "Coral Gables Cnl": "Coral Gables Canal",
          "Little River Cnl": "Little River Canal (C-7)", "Hollywood Cnl": "Hollywood Canal"}


def canals(grid=None):
    """Land cells each major canal runs through -> data/public/canal_cells.csv (canal, row, col)."""
    if grid is None:
        grid = pd.read_csv(PUB / "county_grid.csv", header=None).values
    where = " OR ".join(f"NAME = '{n}'" for n in CANALS)
    feats = tiger("Hydro/MapServer/0", where, "NAME")
    out = set()
    for f in feats:
        if not f.get("geometry"):
            continue
        line = shape(f["geometry"])
        name = CANALS[f["properties"]["NAME"]]
        n = max(2, int(line.length / (DLAT / 4)))
        for i in range(n + 1):                        # walk along the line in quarter-cell steps
            p = line.interpolate(i / n, normalized=True)
            if LAT_S <= p.y <= LAT_N and LON_W <= p.x <= LON_E:
                r, c = cell_of(p.y, p.x)
                if grid[r, c] == 0:
                    out.add((name, r, c))
    df = pd.DataFrame(sorted(out), columns=["canal", "row", "col"]).drop_duplicates(["row", "col"])
    df.to_csv(PUB / "canal_cells.csv", index=False)
    print(df.groupby("canal").size().to_string())
    return df


def as_text(grid, marks=None):
    marks = marks or {}
    return "\n".join("".join(marks.get((r, c), "~" if grid[r, c] else ".") for c in range(grid.shape[1]))
                     for r in range(grid.shape[0]))


if __name__ == "__main__":
    g, zc = build()
    cc = canals(g)
    marks = {(int(r.row), int(r.col)): "c" for r in cc.itertuples()}
    marks.update({(int(r.row), int(r.col)): "Z" for r in zc.itertuples()})
    print(as_text(g, marks))
