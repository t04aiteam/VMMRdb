# Agent notes

Findings moved here from global memory (2026-12-09). Counts are from earlier work and were not re-verified.

- Vietnam vehicle taxonomy comes from the Chotot API (about 3,469 to 3,526 classes). Images come from keyless DuckDuckGo search plus pHash dedup.
- Cleanup removed 46.6K poison images and 981 classes that had zero surviving images.
- A `totalmotorcycle.com` seed (`code/scrape_motorcycles.py seed`) gave a sports-bike-only bias. Logan rejected and deleted that data three times because no sport bikes are wanted. A rebuild needs non-sport coverage, not the totalmotorcycle.com seed alone.
