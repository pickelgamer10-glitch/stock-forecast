"""Universe: today's investable list, and who was in the S&P 500 on any past date.

The live list is current S&P 500 members at or above the market-cap floor.
Backtests must not use it: it contains only companies that ended up large.
They use the dated membership table instead.
"""

from __future__ import annotations

import io
import logging
from datetime import datetime, timezone

import pandas as pd
import requests
import yfinance as yf

from .config import (CONSTITUENTS_URL, HISTORY_START, MEMBERSHIP_PATH, MIN_MARKET_CAP_USD,
                     UNIVERSE_PATH, USER_AGENT)
from .storage import write_parquet_atomic

log = logging.getLogger(__name__)
TICKER_RE = r"[A-Z][A-Z\-]{0,9}"
FAR_FUTURE = pd.Timestamp("2100-01-01")


def _clean(s: pd.Series) -> pd.Series:
    """Yahoo form: BRK-B, not BRK.B."""
    return s.astype("string").str.strip().str.upper().str.replace(".", "-", regex=False)


def parse_constituents(html: str) -> pd.DataFrame:
    df = pd.read_html(io.StringIO(html), attrs={"id": "constituents"})[0]
    df = df.rename(columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector"})
    df["ticker"] = _clean(df["ticker"])
    df = df[df["ticker"].str.fullmatch(TICKER_RE, na=False)]
    return df[["ticker", "name", "sector"]].drop_duplicates("ticker").reset_index(drop=True)


def parse_changes(html: str) -> pd.DataFrame:
    """Index changes, one row per event: date, added, removed (either may be missing)."""
    tables = pd.read_html(io.StringIO(html), flavor="lxml")
    for t in tables:
        t.columns = ["_".join(dict.fromkeys(map(str, c))) if isinstance(c, tuple) else str(c)
                     for c in t.columns]
    df = next((t for t in tables if any(c.lower().startswith("added") for c in t.columns)
               and any(c.lower().startswith("removed") for c in t.columns)), None)
    if df is None:
        raise ValueError(f"index change table not found; tables seen: {[list(t.columns)[:8] for t in tables]}")
    date_col = next(c for c in df.columns if "date" in c.lower())
    added = next(c for c in df.columns if c.lower().startswith("added") and "ticker" in c.lower())
    removed = next(c for c in df.columns if c.lower().startswith("removed") and "ticker" in c.lower())
    out = pd.DataFrame({
        "date": pd.to_datetime(df[date_col], errors="coerce", format="mixed"),
        "added": _clean(df[added]), "removed": _clean(df[removed]),
    })
    return out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


def build_membership(current: list[str], changes: pd.DataFrame,
                     start: str = HISTORY_START) -> pd.DataFrame:
    """Walk the changes backwards from today's list into [start, end) intervals per ticker."""
    floor = pd.Timestamp(start)
    open_until = {t: FAR_FUTURE for t in current}
    rows = []
    for ev in changes[changes["date"] >= floor].sort_values("date", ascending=False).itertuples():
        if pd.notna(ev.added) and ev.added in open_until:
            rows.append((ev.added, ev.date, open_until.pop(ev.added)))
        if pd.notna(ev.removed) and ev.removed not in open_until:
            open_until[ev.removed] = ev.date
    rows += [(t, floor, end) for t, end in open_until.items()]
    df = pd.DataFrame(rows, columns=["ticker", "start", "end"])
    df = df[df["start"] < df["end"]]
    return df.sort_values(["ticker", "start"]).reset_index(drop=True)


def fetch_market_cap(ticker: str) -> float | None:
    try:
        cap = yf.Ticker(ticker).fast_info.get("marketCap")
        return float(cap) if cap else None
    except Exception as exc:
        log.warning("market cap unavailable for %s: %s", ticker, exc)
        return None


def run() -> pd.DataFrame:
    resp = requests.get(CONSTITUENTS_URL, timeout=60, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    current = parse_constituents(resp.text)
    if len(current) < 450:
        raise RuntimeError(f"only {len(current)} constituents parsed; refusing to overwrite")

    membership = build_membership(current["ticker"].tolist(), parse_changes(resp.text))
    write_parquet_atomic(membership, MEMBERSHIP_PATH)

    current["market_cap_usd"] = [fetch_market_cap(t) for t in current["ticker"]]
    missing = current.loc[current["market_cap_usd"].isna(), "ticker"].tolist()
    if len(missing) > 25:
        raise RuntimeError(f"market cap missing for {len(missing)} names; refusing to overwrite")
    current["eligible"] = current["market_cap_usd"] >= MIN_MARKET_CAP_USD
    current["as_of"] = datetime.now(timezone.utc).date().isoformat()
    current = current.sort_values("market_cap_usd", ascending=False).reset_index(drop=True)
    write_parquet_atomic(current, UNIVERSE_PATH)
    log.info("members now %d, eligible %d, ever since %s: %d, no market cap: %s", len(current),
             current["eligible"].sum(), HISTORY_START, membership["ticker"].nunique(), missing)
    return current


def load_universe() -> pd.DataFrame:
    return pd.read_parquet(UNIVERSE_PATH)


def load_membership() -> pd.DataFrame:
    return pd.read_parquet(MEMBERSHIP_PATH)


def member_mask(membership: pd.DataFrame, dates: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    """Boolean dates x tickers: was this ticker in the index on this date?"""
    mask = pd.DataFrame(False, index=dates, columns=tickers)
    for r in membership.itertuples():
        if r.ticker in mask.columns:
            mask.loc[(dates >= r.start) & (dates < r.end), r.ticker] = True
    return mask
