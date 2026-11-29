"""Geocode street addresses with the US Census batch geocoder (public, no key).

Centene's directory has no lat/long, and the OIG exclusion list only has a mailing address, so both are
geocoded here. Results are cached in data/raw/geocoded.json as {address_key: [lat, lon]}; a miss is stored
as null and the builder falls back to the ZIP center.
"""
import csv
import io

import requests
from fhir_common import load, save

URL = "https://geocoding.geo.census.gov/geocoder/locations/addressbatch"


def geocode(addresses, chunk=1000):
    """addresses: {key: (street, city, state, zip)}. Returns the full cache."""
    cache = load("geocoded.json") or {}
    todo = [k for k in addresses if k not in cache]
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        buf = io.StringIO()
        w = csv.writer(buf)
        for j, k in enumerate(part):
            w.writerow([j, *addresses[k]])
        r = requests.post(URL, files={"addressFile": ("a.csv", buf.getvalue(), "text/csv")},
                          data={"benchmark": "Public_AR_Current"}, timeout=600)
        r.raise_for_status()
        for row in csv.reader(io.StringIO(r.text)):
            if not row or not row[0].isdigit():
                continue
            k = part[int(row[0])]
            if len(row) > 5 and row[2] == "Match" and row[5]:
                lon, lat = map(float, row[5].split(","))
                cache[k] = [lat, lon]
            else:
                cache[k] = None
        for k in part:
            cache.setdefault(k, None)
        save(cache, "geocoded.json")
        print(f"geocoded {min(i + chunk, len(todo))}/{len(todo)}  matched so far "
              f"{sum(v is not None for v in cache.values())}/{len(cache)}", flush=True)
    return cache
