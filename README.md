# stock-forecast

Research pipeline that ranks US large-cap stocks (market cap of at least $25B) for 7-day, 30-day, and 1-year horizons. Not financial advice. Every prediction is logged and graded later.

Decisions are in [docs/phase0-decisions.md](docs/phase0-decisions.md).

## Status

- **Phase 0:** decisions recorded.
- **Phase 1 (in progress):** point-in-time data ingestion running on GitHub Actions.
  - `universe`: weekly rebuild of the market-cap-filtered list (`data/universe.parquet`).
  - `prices`: weekdays after the US close, stored as monthly partitions in `data/prices/`. Keeps both the raw close and the adjusted close.
  - `fundamentals`: monthly, from SEC EDGAR companyfacts. Each value is tagged with its filing date so later phases can query only what was known on a given day (`src/stockforecast/pit.py`).

## Running locally

```bash
pip install -r requirements.txt
PYTHONPATH=src pytest -q
PYTHONPATH=src python -m stockforecast.ingest universe
PYTHONPATH=src python -m stockforecast.ingest prices --start 2015-01-01
PYTHONPATH=src python -m stockforecast.ingest fundamentals
```

## Configuration (GitHub repository variables, optional)

- `UNIVERSE_SOURCE_URL`: holdings CSV used for the starting list. Defaults to the iShares Russell 1000 file.
- `SEC_USER_AGENT`: identifier sent to SEC. Defaults to a generic name. SEC asks clients to include a contact address; set this variable if you want to add one.

## Known limits

- The universe source URL and Yahoo Finance access were not verified from the build environment. The first Actions run is the real test.
- yfinance is unofficial. Validate a sample of prices against a second source before relying on it.
- The data files are committed to git. Monthly partitions keep daily commits small, but watch repository size and move to release assets if it grows.
