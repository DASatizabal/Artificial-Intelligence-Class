"""Shared helpers for reading public FHIR provider directories (CMS Interoperability rule, Da Vinci PDex Plan-Net).

Our 7 specialties map to NUCC taxonomy codes. Primary care counts family medicine, internal medicine,
general practice and pediatrics (the four codes a plan lists as PCPs).
"""
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# the 16 ZIPs the planner already uses (Broward and Miami-Dade)
ZIPS = ["33309", "33317", "33024", "33025", "33027", "33029", "33015", "33014",
        "33012", "33135", "33139", "33155", "33156", "33176", "33186", "33030"]

NUCC = {
    "207Q00000X": "primary care",       # family medicine
    "207R00000X": "primary care",       # internal medicine
    "208D00000X": "primary care",       # general practice
    "208000000X": "primary care",       # pediatrics
    "207RC0000X": "cardiology",
    "207V00000X": "ob-gyn",
    "207VG0400X": "ob-gyn",             # gynecology
    "207VX0000X": "ob-gyn",             # obstetrics
    "2084P0800X": "psychiatry",
    "207N00000X": "dermatology",
    "207X00000X": "orthopedic surgery",
    "207RE0101X": "endocrinology",
}

PLAN_NET = "http://hl7.org/fhir/us/davinci-pdex-plan-net/StructureDefinition/"


def session():
    s = requests.Session()
    s.headers["Accept"] = "application/fhir+json"
    return s


def get(s, url, params=None, tries=3, timeout=120):
    """GET with a few polite retries; returns parsed JSON."""
    for i in range(tries):
        try:
            r = s.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(3 * (i + 1))
                continue
            r.raise_for_status()
        except (requests.Timeout, requests.ConnectionError):
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"failed after {tries} tries: {url} {params}")


def pages(s, url, params):
    """Follow a FHIR Bundle's next links; yields resources."""
    while url:
        b = get(s, url, params)
        params = None
        for e in b.get("entry", []):
            yield e["resource"]
        url = next((link["url"] for link in b.get("link", []) if link.get("relation") == "next"), None)


def save(obj, name):
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / name).write_text(json.dumps(obj))


def load(name):
    p = RAW / name
    return json.loads(p.read_text()) if p.exists() else None


def ref_id(ref):
    return ref.rsplit("/", 1)[-1] if ref else None


def accepting(role):
    for x in role.get("extension", []):
        if x["url"].endswith("newpatients"):
            for y in x.get("extension", []):
                for c in y.get("valueCodeableConcept", {}).get("coding", []):
                    return c.get("code") == "newpt"
    return None


def networks(role):
    return [x.get("valueReference", {}).get("display") for x in role.get("extension", [])
            if x["url"].endswith("network-reference")]


def specialty_of(role):
    for sp in role.get("specialty", []):
        for c in sp.get("coding", []):
            if c.get("code") in NUCC:
                return NUCC[c["code"]], c["code"]
    return None, None


def npi_of(practitioner):
    for i in practitioner.get("identifier", []):
        if "npi" in i.get("system", "").lower():
            return i.get("value")
    return None


def languages_of(practitioner):
    out = []
    for c in practitioner.get("communication", []):
        for cd in c.get("coding", []):
            name = cd.get("display") or cd.get("code")
            if name:
                out.append(name.strip().title())
        if c.get("text"):
            out.append(c["text"].strip().title())
    return sorted(set(out))
