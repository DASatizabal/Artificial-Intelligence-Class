# Provider Network: our health plan's network from real public directories

Every Part of the project now plans with this network and this map, instead of the made-up 120-doctor
directory and the made-up 40 x 30 county. The old synthetic version is kept in history at commit 8eefe26.

![network map](docs/network_map.png)

## Where the data comes from

| What | Source | Real or made up |
|---|---|---|
| Doctors in the market | Humana Healthy Horizons in Florida and Sunshine Health (Centene) Medicaid provider directories, read through their public FHIR APIs (CMS Interoperability rule, Da Vinci PDex Plan-Net). Pulled Nov 29, 2026. | Real |
| Specialty | NUCC taxonomy code on each directory listing, mapped to our 7 specialties (`src/fhir_common.py`) | Real |
| Office location | Humana: lat/long in the directory. Sunshine: street address geocoded with the US Census geocoder. 22 offices fell back to the ZIP center. | Real |
| Languages, accepting new patients, which plan lists the doctor | Directory listings (English is added for everyone, since directories list the languages spoken besides English) | Real |
| Excluded doctors | OIG List of Excluded Individuals/Entities (LEIE, `UPDATED.csv`): doctors whose NPI is on it, plus LEIE-listed doctors whose address is in our 16 ZIPs and specialties | Real records only |
| Map | 1-mile grid, 57 rows x 30 columns, Fort Lauderdale to Homestead. Water from Census TIGER areal hydrography; a water cell a major road crosses stays open (causeways and bridges). ZIP centers from the Census ZCTA gazetteer. Canals from TIGER linear hydrography. | Real |
| Doctor names | Made-up, unique, in the "Dr. Surname" form the NLP slot parser reads. NPIs and real names are dropped. | Made up |
| Which doctors our plan contracts with | A seeded random 80% of the market (the other 20% are "not contracted"). LEIE doctors are never in network. | Made up (seed 42) |
| Office hours, panel capacity, panel size, new-patient slots | No directory publishes these, so they keep the old seeded distributions | Made up (seed 42) |

## The numbers

| | Doctors |
|---|---|
| Humana Healthy Horizons (FL Medicaid), our 16 ZIPs, 7 specialties | 245 |
| Sunshine Health (FL Medicaid and its state specialty plans) | 103 |
| Listed by both plans (deduped by NPI) | 18 |
| Market after dedupe | 330 |
| Plan doctors found on the LEIE by NPI | 0 (plans screen for this) |
| LEIE-listed doctors at addresses in our ZIPs, added as excluded | 34 |
| **Our directory (`outputs/kb/providers.csv`)** | **364: 265 in network, 65 not contracted, 34 excluded** |

By specialty (in network / not contracted / excluded): primary care 131 / 31 / 28, cardiology 37 / 6 / 0,
psychiatry 42 / 12 / 1, ob-gyn 26 / 3 / 4, orthopedic surgery 13 / 4 / 0, dermatology 9 / 6 / 1,
endocrinology 7 / 3 / 0. 67% of doctors speak Spanish, 5.5% Haitian Creole.

## How it runs

```bash
pip install -r requirements.txt
# stage 1, needs the internet once (about 15 minutes); results are cached in data/raw/
python src/fetch_humana.py
python src/fetch_centene.py fetch && python src/fetch_centene.py practitioners
python src/geo.py                       # real grid, ZIP centers, canals -> data/public/
curl -o data/raw/leie_UPDATED.csv https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv
python src/build_network.py market      # combine, dedupe, LEIE -> data/public/market_providers.csv
# stage 2, offline and seeded (this is what run_all.py runs)
python src/build_network.py network     # our plan's network -> outputs/kb/
python src/distribute.py kb             # copy into every Part's data/kb
python src/map_figure.py                # docs/network_map.png
```

`data/public/market_providers.csv` is committed, so stage 2 and the whole project run without the internet.
`data/raw/` (real names and NPIs, plus the NPI-to-provider-ID crosswalk) is git-ignored and never committed.

## Things the APIs taught us (and how the code handles them)

- Humana's server times out on chained searches (`PractitionerRole?location.address-postalcode=`), so the
  fetch goes in two steps: offices by ZIP, then roles at batches of 40 offices.
- Each Humana role carries one network tag; Florida Medicaid is "Humana Healthy Horizons in FL".
- Centene's server ignores the `network` filter, takes only one specialty per query, rejects long OR lists,
  and sometimes returns a full first page with no "next" link. The fetcher filters network and specialty
  itself, uses batches of 20 offices, removes repeated records, and retries a page that looks cut off.
- Sunshine's Florida Medicaid business shows up as several networks: Medicaid FL (71), Children's Medical
  Services FL, Child Welfare FL, Serious Mental Illness FL and HIV/AIDS Specialty Program FL. All count.
- Molina has no public directory API (its developer portal needs registration), so it was left out.

## Limits to keep in mind

- Coverage is only as good as the public directories. Sunshine returned no doctors in our specialties in
  Pinecrest (33156), and two Centene offices failed every request and were skipped.
- Directories are known to have stale listings (CMS secret-shopper studies), so "real" means "what the plan
  publishes", not "verified open".
- Only our 16 ZIPs are pulled. A doctor right across a ZIP line is not in the market.
- The 80% contracting draw is our assumption, not a real contract list.
