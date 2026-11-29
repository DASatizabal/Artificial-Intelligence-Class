"""Build our health plan's provider network from two real Florida Medicaid directories.

Stage 1, market (needs the internet once; python build_network.py market):
  * Humana Healthy Horizons in Florida + Sunshine Health (Centene) Medicaid doctors in our 16 ZIPs and 7
    specialties, from their public FHIR provider directories (CMS Interoperability rule, Plan-Net).
  * Combine and dedupe by NPI. A doctor in both plans is one row with plans "Humana;Sunshine".
  * Real data kept: specialty (NUCC), office location (lat/long), ZIP, city, languages, accepting new patients,
    which plans list the doctor.
  * The OIG exclusion list (LEIE): doctors whose NPI is on it are flagged, and LEIE-listed doctors whose
    address is in our ZIPs and specialties are added as excluded providers. Nobody is marked excluded at
    random: the excluded flag only ever comes from a real LEIE record.
  * Names and NPIs are dropped. Each doctor gets a provider ID and a made-up name in stage 2. The real
    NPI-to-ID crosswalk stays in data/raw/ (not committed).
  Output: data/public/market_providers.csv (committed, no names or NPIs).

Stage 2, our network (offline, seeded 42; python build_network.py network):
  * Office lat/long -> 1-mile grid cell (geo.py).
  * Our plan contracts with a random 80% of the market doctors (the rest become out-of-network); LEIE-listed
    doctors are never in network.
  * Made up and seeded, because no directory publishes them: names, office hours, panel capacity, panel size.
  Output: outputs/kb/providers.csv, county_grid.csv, zip_cells.csv, access_standards.csv.
"""
import hashlib
import shutil
import sys
from collections import Counter

import geo
import numpy as np
import pandas as pd
from fhir_common import ROOT, ZIPS

PUB, OUT = ROOT / "data" / "public", ROOT / "outputs" / "kb"
SEED = 42
KEEP = 0.80
SPEC_ORDER = ["primary care", "cardiology", "dermatology", "endocrinology", "ob-gyn", "orthopedic surgery", "psychiatry"]
STANDARDS = {"primary care": 5, "cardiology": 10, "dermatology": 10, "endocrinology": 15,
             "ob-gyn": 15, "orthopedic surgery": 10, "psychiatry": 10}     # CMS large metro, 42 CFR 422.116
LEIE_SPEC = {"GENERAL PRACTICE": "primary care", "GENERAL PRACTICE/FP": "primary care", "FAMILY PRACTICE": "primary care",
             "INTERNAL MEDICINE": "primary care", "PEDIATRICS": "primary care", "CARDIOLOGY": "cardiology",
             "DERMATOLOGY": "dermatology", "ENDOCRINOLOGY": "endocrinology", "GYN/OBS": "ob-gyn",
             "ORTHOPEDICS": "orthopedic surgery", "PSYCHIATRY": "psychiatry"}
LANG_FIX = {"Creole": "Haitian Creole", "Creoles": "Haitian Creole", "Haitian": "Haitian Creole",
            "French Creole": "Haitian Creole", "Spanish; Castilian": "Spanish"}
SURNAMES = ["Garcia", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Perez", "Sanchez", "Ramirez", "Torres",
            "Pierre", "Joseph", "Charles", "Silva", "Santos", "Oliveira", "Smith", "Johnson", "Williams", "Brown", "Jones",
            "Miller", "Davis", "Wilson", "Moore", "Taylor", "Anderson", "Thomas", "Jackson", "White", "Harris", "Clark",
            "Lewis", "Walker", "Hall", "Allen", "Young", "King", "Wright", "Scott", "Green", "Baker", "Adams", "Nelson",
            "Hill", "Campbell", "Mitchell", "Roberts", "Carter", "Phillips", "Evans", "Turner", "Diaz", "Cruz", "Reyes",
            "Morales", "Ortiz", "Gutierrez", "Chavez", "Ramos", "Vargas", "Castillo", "Mendoza", "Rivera", "Alvarez",
            "Romero", "Herrera", "Medina", "Aguilar", "Vega", "Castro", "Ruiz", "Fernandez", "Jimenez", "Moreno", "Delgado",
            "Soto", "Rojas", "Navarro", "Guerrero", "Rios", "Valdez", "Salazar", "Fuentes", "Cabrera", "Acosta", "Figueroa",
            "Molina", "Suarez", "Pacheco", "Espinoza", "Cortes", "Sandoval", "Miranda", "Luna", "Ibarra", "Beaumont",
            "Dupont", "Laurent", "Moise", "Etienne", "Toussaint", "Desir", "Augustin", "Baptiste", "Louis", "Costa",
            "Pereira", "Almeida", "Ferreira", "Carvalho", "Gomes", "Ribeiro", "Martins", "Rocha", "Lima", "Bennett",
            "Coleman", "Foster", "Hughes", "Price"]


# ---------------------------------------------------------------- stage 1: the real market
def norm_langs(langs):
    out = {"English"}                              # directories list the languages spoken besides English
    for x in langs or []:
        x = LANG_FIX.get(x, x)
        if x and x.lower() not in ("english", "unknown", "other"):
            out.add(x)
    return sorted(out, key=lambda s: (s != "English", s))


def leie_frame():
    L = pd.read_csv(ROOT / "data" / "raw" / "leie_UPDATED.csv", dtype=str).fillna("")
    L = L[(L["STATE"] == "FL") & (L["REINDATE"].isin(["", "0", "00000000"]))]     # still excluded (not reinstated)
    L["zip5"] = L["ZIP"].str[:5]
    L["npi_ok"] = L["NPI"].where(L["NPI"].str.fullmatch(r"[1-9]\d{9}"), "")
    return L


def market():
    import fetch_centene
    import fetch_humana
    from geocode import geocode

    h = pd.DataFrame(fetch_humana.rows())
    c = pd.DataFrame(fetch_centene.rows())
    leie = leie_frame()
    extra = leie[leie["zip5"].isin(ZIPS) & leie["SPECIALTY"].isin(LEIE_SPEC)].copy()
    extra["address_key"] = extra["ADDRESS"].str.upper().str.strip() + "|" + extra["CITY"].str.upper() + "|FL|" + extra["zip5"]
    addrs = {k: tuple(k.split("|")) for k in pd.concat([c["address_key"], extra["address_key"]]).dropna().unique()}
    geo_cache = geocode(addrs)
    c = pd.DataFrame(fetch_centene.rows())         # rebuild now that the geocode cache is filled
    zc = pd.read_csv(PUB / "zcta_centroids.csv", dtype={"zip": str}).set_index("zip")

    rows = pd.concat([h, c], ignore_index=True)
    rows = rows[rows["zip"].isin(ZIPS) & rows["npi"].notna()].copy()
    rows["geo_source"] = np.where(rows["lat"].notna(), np.where(rows["plan"] == "Humana", "directory", "census geocoder"), "zip center")
    rows["lat"] = rows["lat"].fillna(rows["zip"].map(zc["lat"]))
    rows["lon"] = rows["lon"].fillna(rows["zip"].map(zc["lon"]))
    print(f"doctor-office rows: Humana {len(h)}, Sunshine {len(c)}; in our ZIPs {len(rows)}; "
          f"unique NPIs Humana {h.npi.nunique()}, Sunshine {c.npi.nunique()}")

    out = []
    for npi, g in rows.groupby("npi"):
        g = g.copy()
        g["office"] = g["lat"].round(4).astype(str) + "," + g["lon"].round(4).astype(str)
        spec = Counter(g["specialty"]).most_common(1)[0][0]
        g = g[g["specialty"] == spec]
        # main office: the one listed most often (ties: listed by both plans, then a stable order)
        score = g.groupby("office").agg(n=("plan", "size"), plans=("plan", "nunique"))
        office = score.sort_values(["n", "plans"], ascending=False).index[0]
        o = g[g["office"] == office].iloc[0]
        plans = sorted(g["plan"].unique())
        out.append({"key": hashlib.sha256(f"pn-{npi}".encode()).hexdigest(), "npi": npi, "specialty": spec,
                    "nucc": o["nucc"], "lat": round(float(o["lat"]), 5), "lon": round(float(o["lon"]), 5),
                    "zip": o["zip"], "city": str(o["city"]).title(), "geo_source": o["geo_source"],
                    "languages": ";".join(norm_langs([x for ls in g["languages"] for x in ls])),
                    "accepting_new": int(bool(g["accepting_new"].fillna(False).astype(bool).any())),
                    "plans": ";".join(plans), "in_humana": int("Humana" in plans), "in_sunshine": int("Sunshine" in plans),
                    "offices_listed": int(g["office"].nunique()), "leie_excluded": 0, "leie_type": ""})
    m = pd.DataFrame(out)
    hit = m["npi"].isin(set(leie["npi_ok"]) - {""})
    m.loc[hit, "leie_excluded"] = 1
    m.loc[hit, "leie_type"] = m.loc[hit, "npi"].map(leie.drop_duplicates("npi_ok").set_index("npi_ok")["EXCLTYPE"])
    print(f"market after NPI dedupe: {len(m)} doctors ({m.in_humana.sum()} Humana, {m.in_sunshine.sum()} Sunshine, "
          f"{((m.in_humana == 1) & (m.in_sunshine == 1)).sum()} in both); on the LEIE by NPI: {int(hit.sum())}")

    # LEIE-listed doctors at addresses in our ZIPs (not in either plan's directory)
    ex = []
    for _, r in extra.iterrows():
        if r["npi_ok"] and r["npi_ok"] in set(m["npi"]):
            continue
        g = geo_cache.get(r["address_key"])
        key_src = r["npi_ok"] or f"{r['LASTNAME']}|{r['FIRSTNAME']}|{r['DOB']}"
        ex.append({"key": hashlib.sha256(f"pn-{key_src}".encode()).hexdigest(), "npi": r["npi_ok"] or None,
                   "specialty": LEIE_SPEC[r["SPECIALTY"]], "nucc": "", "lat": round(g[0] if g else zc.at[r["zip5"], "lat"], 5),
                   "lon": round(g[1] if g else zc.at[r["zip5"], "lon"], 5), "zip": r["zip5"], "city": r["CITY"].title(),
                   "geo_source": "census geocoder" if g else "zip center", "languages": "English", "accepting_new": 0,
                   "plans": "", "in_humana": 0, "in_sunshine": 0, "offices_listed": 1, "leie_excluded": 1,
                   "leie_type": r["EXCLTYPE"]})
    m = pd.concat([m, pd.DataFrame(ex)], ignore_index=True)
    m["spec_rank"] = m["specialty"].map(SPEC_ORDER.index)
    m = m.sort_values(["spec_rank", "key"]).reset_index(drop=True)
    m["provider_id"] = [f"P{i + 1:04d}" for i in range(len(m))]
    (ROOT / "data" / "raw").mkdir(exist_ok=True)
    m[["provider_id", "npi", "plans"]].to_csv(ROOT / "data" / "raw" / "npi_crosswalk.csv", index=False)
    cols = ["provider_id", "specialty", "nucc", "lat", "lon", "zip", "city", "geo_source", "languages", "accepting_new",
            "plans", "in_humana", "in_sunshine", "offices_listed", "leie_excluded", "leie_type"]
    m[cols].to_csv(PUB / "market_providers.csv", index=False)
    print(f"market_providers.csv: {len(m)} doctors, {len(ex)} added from the LEIE")
    print(m.groupby("specialty").agg(doctors=("provider_id", "size"), humana=("in_humana", "sum"),
                                     sunshine=("in_sunshine", "sum"), leie=("leie_excluded", "sum")).to_string())
    return m[cols]


# ---------------------------------------------------------------- stage 2: our plan's network
def fake_names(rng, n):
    """Unique made-up names in the 'Dr. Surname' or 'Dr. Surname-Surname' form the slot parser reads."""
    names = [f"Dr. {s}" for s in rng.permutation(SURNAMES)]
    pairs = [f"Dr. {a}-{b}" for a in SURNAMES for b in SURNAMES if a != b]
    names += [pairs[i] for i in rng.permutation(len(pairs))[: max(0, n - len(names))]]
    return names[:n]


def network():
    rng = np.random.default_rng(SEED)
    m = pd.read_csv(PUB / "market_providers.csv", dtype={"zip": str, "leie_type": str}).fillna({"leie_type": "", "plans": ""})
    grid = pd.read_csv(PUB / "county_grid.csv", header=None).values
    land = np.argwhere(grid == 0)
    cells = []
    for lat, lon in zip(m["lat"], m["lon"]):
        r, c = geo.cell_of(lat, lon)
        if grid[r, c]:                                     # office in a water cell (a marina, an island): nearest land
            r, c = map(int, land[np.argmin(((land - [r, c]) ** 2).sum(1))])
        cells.append((r, c))
    m["row"], m["col"] = [r for r, _ in cells], [c for _, c in cells]
    m["name"] = fake_names(rng, len(m))
    contracted = rng.random(len(m)) < KEEP
    m["in_network"] = np.where(m["leie_excluded"] == 1, 0, contracted.astype(int))
    m["network_status"] = np.where(m["leie_excluded"] == 1, "excluded (OIG LEIE)",
                                   np.where(m["in_network"] == 1, "in network", "not contracted"))
    # not in any public directory, so made up (same distributions as the old synthetic directory)
    m["open_hour"] = rng.choice([7, 8, 9], len(m))
    m["close_hour"] = rng.choice([16, 17, 18, 19, 20], len(m), p=[0.2, 0.35, 0.25, 0.12, 0.08])
    pc = m["specialty"] == "primary care"
    m["panel_capacity"] = np.where(pc, rng.choice([800, 1200, 1500, 2000], len(m)), rng.choice([300, 500, 700], len(m)))
    m["panel_size"] = (m["panel_capacity"] * rng.uniform(0.45, 1.0, len(m))).astype(int)
    cols = ["provider_id", "name", "specialty", "row", "col", "in_network", "accepting_new", "languages", "open_hour",
            "close_hour", "panel_capacity", "panel_size", "zip", "city", "lat", "lon", "plans", "network_status",
            "leie_excluded"]
    OUT.mkdir(parents=True, exist_ok=True)
    m[cols].to_csv(OUT / "providers.csv", index=False)
    for f in ("county_grid.csv", "zip_cells.csv", "canal_cells.csv"):
        shutil.copy(PUB / f, OUT / f)
    pd.DataFrame([{"specialty": s, "max_miles": v} for s, v in STANDARDS.items()]).to_csv(OUT / "access_standards.csv", index=False)
    print(f"providers.csv: {len(m)} doctors | in network {m.in_network.sum()} | not contracted "
          f"{(m.network_status == 'not contracted').sum()} | excluded (LEIE) {m.leie_excluded.sum()}")
    print(pd.crosstab(m["specialty"], m["network_status"]).to_string())
    return m[cols]


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "network"
    if step in ("market", "all"):
        market()
    if step in ("network", "all"):
        network()
