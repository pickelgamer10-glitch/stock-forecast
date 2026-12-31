"""Shared paths and settings for the ingestion pipeline."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
UNIVERSE_PATH = DATA_DIR / "universe.parquet"
PRICES_DIR = DATA_DIR / "prices"
FUNDAMENTALS_PATH = DATA_DIR / "fundamentals" / "facts.parquet"

# Universe rule from docs/phase0-decisions.md
MIN_MARKET_CAP_USD = 25_000_000_000

# Candidate list: S&P 500 constituents (free public table), then filtered by market cap.
UNIVERSE_SOURCE_URL = os.environ.get("UNIVERSE_SOURCE_URL") or (
    "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
)

# SEC asks automated clients to identify themselves. Use a generic name
# unless the owner sets SEC_USER_AGENT to include a contact address.
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT") or "stock-forecast-research-pipeline/0.1"

PRICE_CHUNK_SIZE = 100
SEC_REQUEST_DELAY_SECONDS = 0.15  # SEC allows about 10 requests per second
