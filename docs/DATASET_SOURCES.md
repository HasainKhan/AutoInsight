# Dataset sources and provenance checklist

> These pointers come from a web search. Licences and exact schemas were **not** verified when this was
> written. Open each page, read the licence/terms, and record the facts below before using the data.

## CarDekho (static CSV)
- Kaggle: "Vehicle dataset from CarDekho" (author: Nehal Birla) – https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho
  Several files exist; `car details v4.csv` is the richest (as far as known, it has engine, power, location columns).
  **Use ONE file only** (different files are different versions of overlapping data).
- Kaggle: "CarDekho Used Car Dataset" (author: manishkr1754) – search the title on Kaggle.

## Cars24
- No verified static CSV was found. Options: (a) a Kaggle/GitHub dataset whose description clearly states it was
  collected from Cars24 and has an acceptable licence; (b) a scraper (e.g. Apify actors) – check Cars24's terms of
  service and discuss with your guide first.
- If you cannot verify a Cars24 dataset, **do not** add one. The pipeline runs on CarDekho alone and records that
  only one source was integrated; say so in your report.

## Provenance table to complete (goes in the report, chapter "Dataset description")
| Item | CarDekho | Cars24 |
|---|---|---|
| Dataset title / URL | | |
| Author / publisher | | |
| Licence / usage terms | | |
| Download date | | |
| File used | | |
| Rows × columns (from `inspect_dataset.py`) | | |
| Price unit (INR / lakh) | | |
| Collection method (scraped / exported) | | |

`results/data_provenance.json` (written by the pipeline) records the file name, SHA-256 hash, shape,
column mapping and price-unit decision for each file loaded.


## Files actually used in this project
| Source | File used | Rows x cols (raw) | Notes |
|---|---|---|---|
| CarDekho | `Car details v3.csv` (Kaggle "Vehicle dataset from CarDekho") | 8128 x 13 | 1202 exact duplicate rows removed; price in INR; no location/body type |
| Cars24 | `cars_24_combined.csv` (Selenium scrape of cars24.com; README + scraper notebook supplied) | 8015 x 10 | no duplicates; price in INR; Location is an RTO code (mapped to state); has body type; no engine/power/mileage |

Not used: `car details v4.csv`, `CAR DETAILS FROM CAR DEKHO.csv`, `car data.csv` (other versions/samples of CarDekho-related data with different
schemas and price distributions; v4 is premium-skewed). To use v4 instead, set `datasets.cardekho.file` in `config/config.json`.
Licences/terms were not stated in the files supplied - check the Kaggle page and Cars24's terms and cite them.
