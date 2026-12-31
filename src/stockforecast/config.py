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

# Free public holdings file used as the starting list of US large caps.
# Override with the UNIVERSE_SOURCE_URL repository variable if it moves.
UNIVERSE_SOURCE_URL = os.environ.get("UNIVERSE_SOURCE_URL") or (
    "https://www.ishares.com/us/products/239707/ishares-russell-1000-etf/"
    "1467271812596.ajax?fileType=csv&fileName=IWB_holdings&dataType=fund"
)

# SEC asks automated clients to identify themselves. Use a generic name
# unless the owner sets SEC_USER_AGENT to include a contact address.
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT") or "stock-forecast-research-pipeline/0.1"

PRICE_CHUNK_SIZE = 100
SEC_REQUEST_DELAY_SECONDS = 0.15  # SEC allows about 10 requests per second
