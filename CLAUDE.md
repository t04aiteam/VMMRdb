# VMMRdb

## `data/2 - Finding Motorcycle Data.ipynb` cannot run — don't try to revive it

Three dependencies are permanently gone:

- **Azure Bing Image Search** (`azure.cognitiveservices.search.imagesearch`) — Microsoft
  retired all Bing Search APIs in Aug 2025. Dead even with a valid key.
- **`randomdatautilities`** (`get_image_metadata` / `get_target_image`) — a private package
  by the original author (leogo, Regis MSDS practicum). Not on PyPI, source lost.
- **`data/motorcycle_data/` seed folder** — missing. It supplied the make/model/year class
  names.

Do not spend time getting a Bing key or hunting the lost library. That path is closed
upstream, not misconfigured locally.

## Replacement: `code/scrape_motorcycles.py` (keyless)

- `seed` crawls totalmotorcycle.com: `/<year>-motorcycle-models` →
  `/motorcycles/<year>/<Mfg>-models` → model-review slugs → class list
  (e.g. `2018 indian chief classic`). 2018 yields 560 classes.
- `images` uses DuckDuckGo via the `ddgs` package (no key) → `data/motorcycle_data/<class>/`.
- Resumable — skips folders that are already full.
- Gotcha: a totalmotorcycle.com seed is sports-bike-only. Logan rejected and deleted that data 3 times (no sport bikes wanted); the Vietnam class list comes from the Chotot API. Past findings: `docs/agent-notes.md`.

```bash
uv run --with requests --with beautifulsoup4 --with ddgs code/scrape_motorcycles.py
```
