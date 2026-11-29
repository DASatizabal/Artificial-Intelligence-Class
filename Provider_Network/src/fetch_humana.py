"""Pull Humana Healthy Horizons in Florida (Medicaid) doctors in our 16 ZIPs from Humana's public FHIR directory.

Steps (a two-step search, because chained searches time out on this server):
  1. Location?address-postalcode=<zip>                      every office in the ZIP, with lat/long
  2. PractitionerRole?location=<40 ids>&specialty=<codes>   roles at those offices in our specialties
  3. keep roles tagged with the network "Humana Healthy Horizons in FL"
  4. Practitioner?_id=<ids>                                 NPI and languages
Raw results are cached in data/raw/ (not committed: they hold real names).
"""
from fhir_common import (
    NUCC,
    ZIPS,
    accepting,
    get,
    languages_of,
    load,
    networks,
    npi_of,
    pages,
    ref_id,
    save,
    session,
    specialty_of,
)

BASE = "https://fhir.humana.com/api"
NETWORK = "Humana Healthy Horizons in FL"
BATCH = 40


def fetch():
    s = session()
    locs = load("humana_locations.json") or {}
    for z in ZIPS:
        if z in locs:
            continue
        locs[z] = list(pages(s, f"{BASE}/Location", {"address-postalcode": z, "_count": 200}))
        print(f"Humana {z}: {len(locs[z])} locations", flush=True)
        save(locs, "humana_locations.json")

    roles = load("humana_roles.json") or {}
    codes = ",".join(NUCC)
    for z in ZIPS:
        if z in roles:
            continue
        ids, got = [loc["id"] for loc in locs[z]], []
        for i in range(0, len(ids), BATCH):
            got += list(pages(s, f"{BASE}/PractitionerRole",
                              {"location": ",".join(ids[i:i + BATCH]), "specialty": codes, "_count": 200}))
        roles[z] = [r for r in got if NETWORK in networks(r)]
        print(f"Humana {z}: {len(got)} roles in our specialties, {len(roles[z])} in {NETWORK}", flush=True)
        save(roles, "humana_roles.json")

    pracs = load("humana_practitioners.json") or {}
    need = sorted({ref_id(r["practitioner"]["reference"]) for z in roles for r in roles[z]} - set(pracs))
    for i in range(0, len(need), 50):
        b = get(s, f"{BASE}/Practitioner", {"_id": ",".join(need[i:i + 50]), "_count": 50})
        for e in b.get("entry", []):
            pracs[e["resource"]["id"]] = e["resource"]
    save(pracs, "humana_practitioners.json")
    print(f"Humana practitioners: {len(pracs)}", flush=True)
    return locs, roles, pracs


def rows():
    """One row per (doctor, office) in the Humana Medicaid network."""
    locs, roles, pracs = load("humana_locations.json"), load("humana_roles.json"), load("humana_practitioners.json")
    loc_by_id = {loc["id"]: loc for z in locs for loc in locs[z]}
    out = []
    for z in roles:
        for r in roles[z]:
            p = pracs.get(ref_id(r["practitioner"]["reference"]))
            spec, code = specialty_of(r)
            if not p or not spec:
                continue
            for lref in r.get("location", []):
                loc = loc_by_id.get(ref_id(lref["reference"]))
                if not loc or not loc.get("position"):
                    continue
                a = loc.get("address", {})
                out.append({"plan": "Humana", "npi": npi_of(p), "specialty": spec, "nucc": code,
                            "accepting_new": accepting(r), "languages": languages_of(p), "gender": p.get("gender"),
                            "zip": a.get("postalCode", "")[:5], "city": a.get("city"),
                            "lat": loc["position"]["latitude"], "lon": loc["position"]["longitude"],
                            "name_real": " ".join((p.get("name") or [{}])[0].get("given", []) + [(p.get("name") or [{}])[0].get("family", "")])})
    return out


if __name__ == "__main__":
    fetch()
    print(len(rows()), "Humana doctor-office rows")
