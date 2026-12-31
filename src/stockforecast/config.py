"""Shared paths and settings."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
UNIVERSE_PATH = DATA_DIR / "universe.parquet"
MEMBERSHIP_PATH = DATA_DIR / "membership.parquet"
PRICES_DIR = DATA_DIR / "prices"
MARKET_PATH = DATA_DIR / "market.parquet"
NEWS_DIR = DATA_DIR / "news"
FUNDAMENTALS_PATH = DATA_DIR / "fundamentals" / "facts.parquet"
MODELS_DIR = DATA_DIR / "models"
PREDICTIONS_DIR = DATA_DIR / "predictions"
RESULTS_DIR = DATA_DIR / "results"
SITE_DIR = REPO_ROOT / "site"

MIN_MARKET_CAP_USD = 25_000_000_000
HISTORY_START = "2010-01-01"

CONSTITUENTS_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
# Dated index membership, MIT licensed: https://github.com/fja05680/sp500
_SP500 = "https://raw.githubusercontent.com/fja05680/sp500/master/"
INTERVALS_URL = _SP500 + "S%26P%20500%20Ticker%20Intervals.csv"
CHANGES_URL = _SP500 + "inputs/sp500_changes.csv"
USER_AGENT = "stock-forecast-research-pipeline/0.2"
# SEC refuses clients that give no contact address. Only the owner can supply one,
# as the SEC_USER_AGENT repository secret. Empty means: skip fundamentals.
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "").strip()

BENCHMARK = "SPY"
MARKET_TICKERS = ["SPY", "^VIX", "^TNX", "^IRX"]

# Horizon name -> holding period in trading days
HORIZONS = {"7d": 5, "30d": 21, "1y": 252}
# Days between new portfolios in the backtest. 1y uses 12 overlapping monthly tranches.
REBALANCE_DAYS = {"7d": 5, "30d": 21, "1y": 21}
TOP_N = 20
COST_PER_SIDE = 0.0010  # 10 bps of traded value: commission, spread and slippage

PRICE_CHUNK_SIZE = 100
SEC_REQUEST_DELAY_SECONDS = 0.15
