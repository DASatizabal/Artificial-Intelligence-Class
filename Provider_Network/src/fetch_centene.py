"""Pull Sunshine Health (Centene) Florida Medicaid doctors in our 16 ZIPs from Centene's public FHIR directory.

Centene's server (HAPI FHIR) ignores the `network` search filter, so the steps are:
  1. Location?address-postalcode=<zip>                      every office in the ZIP (no lat/long here)
  2. PractitionerRole?location=<ids>&specialty=<codes>      roles at those offices in our specialties
  3. keep roles whose network-reference extension points at a Sunshine Florida Medicaid network
  4. Practitioner/<id>                                      NPI and languages
  5. geocode office addresses with the US Census geocoder (geocode.py)
Raw results are cached in data/raw/ (not committed: they hold real names).
"""
import collections
import sys

from fhir_common import ZIPS, accepting, get, languages_of, load, npi_of, ref_id, save, session, specialty_of

BASE = "https://iopc-pd.api.centene.com/iopc/pd/fhir/providerdirectory"
BATCH = 20          # the server rejects long OR lists and caps a page at 200
# Centene network Organizations that are Sunshine Health's Florida Medicaid (SMMC) networks: the main plan plus
# its state specialty plans. Names confirmed by Organization lookup (explore()).
MEDICAID_FL = {"71": "Medicaid FL", "70": "Medicaid/Child Welfare - FL", "8040": "Child Welfare - FL",
               "11496": "Children Medical Services FL", "11478": "Serious Mental Illness FL",
               "14795": "HIV/AIDS Specialty Program FL"}


def network_ids(role):
    return [ref_id(x.get("valueReference", {}).get("reference")) for x in role.get("extension", [])
            if x["url"].endswith("network-reference")]


def cpages(s, url, params, page=100):
    """Centene pager. Its server sometimes answers a full first page with no 'next' link, and its pages overlap,
    so: retry a full page that has no next link, drop repeats by id, and stop when a page adds nothing new."""
    params = {**params, "_count": page}
    seen, b = {}, None
    for attempt in range(3):
        b = get(s, url, params)
        if len(b.get("entry", [])) < 200 or any(lk.get("relation") == "next" for lk in b.get("link", [])):
            break
    while b:
        new = 0
        for e in b.get("entry", []):
            rid = e["resource"]["id"]
            if rid not in seen:
                seen[rid] = e["resource"]; new += 1
        nxt = next((lk["url"] for lk in b.get("link", []) if lk.get("relation") == "next"), None)
        if not nxt or not new:
            break
        b = get(s, nxt)
    return list(seen.values())


def roles_at(s, ids):
    """Roles at a batch of offices; if the batch fails, try each office alone and skip the ones that fail."""
    try:
        return cpages(s, f"{BASE}/PractitionerRole", {"location": ",".join(f"Location/{x}" for x in ids)})
    except RuntimeError:
        out = []
        for x in ids:
            try:
                out += cpages(s, f"{BASE}/PractitionerRole", {"location": f"Location/{x}"})
            except RuntimeError:
                print(f"  skipped office {x}", flush=True)
        return out


def fetch(zips=ZIPS):
    s = session()
    locs = load("centene_locations.json") or {}
    for z in zips:
        if z in locs and len(locs[z]) != 200:          # exactly 200 means an old capped pull: redo it
            continue
        locs[z] = [loc for loc in cpages(s, f"{BASE}/Location", {"address-postalcode": z})
                   if loc.get("address", {}).get("postalCode", "").startswith(z)]
        print(f"Centene {z}: {len(locs[z])} locations", flush=True)
        save(locs, "centene_locations.json")

    for z in zips:
        if load(f"centene_roles_{z}.json") is not None:
            continue
        ids, got, n = [loc["id"] for loc in locs[z]], [], 0
        for i in range(0, len(ids), BATCH):
            for r in roles_at(s, ids[i:i + BATCH]):
                n += 1
                if specialty_of(r)[0]:                       # the server takes one specialty at a time, so filter here
                    got.append(r)
        med = sum(1 for r in got if set(network_ids(r)) & set(MEDICAID_FL))
        print(f"Centene {z}: {n} roles, {len(got)} in our specialties, {med} in Sunshine Medicaid", flush=True)
        save(got, f"centene_roles_{z}.json")
    return locs, all_roles()


def all_roles():
    return {z: load(f"centene_roles_{z}.json") or [] for z in ZIPS}


def explore():
    """Count roles per network and print the network names, to pick the Sunshine Medicaid ones."""
    s = session()
    roles = all_roles()
    cnt = collections.Counter(n for z in roles for r in roles[z] for n in network_ids(r))
    for nid, n in cnt.most_common(25):
        org = get(s, f"{BASE}/Organization/{nid}") if nid else {}
        print(f"{nid:>40}  {n:5d}  {org.get('name')}")


def fetch_practitioners():
    s = session()
    roles = all_roles()
    pracs = load("centene_practitioners.json") or {}
    need = sorted({ref_id(r["practitioner"]["reference"]) for z in roles for r in roles[z]
                   if set(network_ids(r)) & set(MEDICAID_FL)} - set(pracs))
    from concurrent.futures import ThreadPoolExecutor

    def one(pid):                                   # this server takes one _id at a time
        try:
            return pid, get(s, f"{BASE}/Practitioner/{pid}", timeout=60)
        except Exception:
            return pid, None
    with ThreadPoolExecutor(6) as ex:
        for pid, res in ex.map(one, need):
            if res:
                pracs[pid] = res
    save(pracs, "centene_practitioners.json")
    print(f"Centene practitioners: {len(pracs)}", flush=True)


def rows():
    """One row per (doctor, office) in the Sunshine Medicaid network. lat/lon come from geocode.py."""
    locs, roles, pracs = load("centene_locations.json"), all_roles(), load("centene_practitioners.json")
    geo = load("geocoded.json") or {}
    loc_by_id = {loc["id"]: loc for z in locs for loc in locs[z]}
    out = []
    for z in roles:
        for r in roles[z]:
            if not set(network_ids(r)) & set(MEDICAID_FL):
                continue
            p = pracs.get(ref_id(r["practitioner"]["reference"]))
            spec, code = specialty_of(r)
            if not p or not spec:
                continue
            for lref in r.get("location", []):
                loc = loc_by_id.get(ref_id(lref["reference"]))
                if not loc:
                    continue
                a = loc.get("address", {})
                key = address_key(a)
                g = geo.get(key)
                out.append({"plan": "Sunshine", "npi": npi_of(p), "specialty": spec, "nucc": code,
                            "accepting_new": accepting(r) if accepting(r) is not None else accepting(loc),
                            "languages": languages_of(p), "gender": p.get("gender"),
                            "zip": a.get("postalCode", "")[:5], "city": (a.get("city") or "").title(),
                            "lat": g[0] if g else None, "lon": g[1] if g else None, "address_key": key,
                            "name_real": " ".join((p.get("name") or [{}])[0].get("given", []) + [(p.get("name") or [{}])[0].get("family", "")])})
    return out


def address_key(a):
    return "|".join([(a.get("line") or [""])[0].upper().strip(), (a.get("city") or "").upper(), a.get("state") or "FL",
                     (a.get("postalCode") or "")[:5]])


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "fetch"
    if step == "fetch":
        fetch(sys.argv[2:] or ZIPS)
    elif step == "explore":
        explore()
    elif step == "practitioners":
        fetch_practitioners()
