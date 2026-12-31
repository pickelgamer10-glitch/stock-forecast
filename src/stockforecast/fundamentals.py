"""Fundamentals from SEC EDGAR companyfacts, stored with the filing date as the availability date."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import pandas as pd
import requests

from .config import FUNDAMENTALS_PATH, SEC_REQUEST_DELAY_SECONDS, SEC_USER_AGENT
from .storage import upsert, write_parquet_atomic

log = logging.getLogger(__name__)

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# US GAAP concepts used by later phases. Add more here, not in the model code.
CONCEPTS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "GrossProfit",
    "OperatingIncomeLoss",
    "NetIncomeLoss",
    "EarningsPerShareDiluted",
    "NetCashProvidedByUsedInOperatingActivities",
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "Assets",
    "Liabilities",
    "StockholdersEquity",
    "LongTermDebt",
    "CommonStockSharesOutstanding",
]
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "20-F/A"}
KEYS = ["ticker", "concept", "unit", "period_start", "period_end", "accession"]
COLUMNS = KEYS + ["value", "fiscal_year", "fiscal_period", "form", "filed", "ingested_at"]


def _sec_key(ticker: str) -> str:
    """SEC writes share classes with a dot (BRK.B); our universe uses a dash (BRK-B)."""
    return ticker.replace("-", ".")


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    return s


def cik_map(session: requests.Session) -> dict[str, int]:
    """Ticker to CIK. SEC uses dashes in tickers (BRK-B), so normalize to dots."""
    resp = session.get(SEC_TICKERS_URL, timeout=60)
    resp.raise_for_status()
    out = {}
    for row in resp.json().values():
        out[row["ticker"].upper().replace("-", ".")] = int(row["cik_str"])
    return out


def parse_companyfacts(payload: dict, ticker: str, ingested_at: str) -> pd.DataFrame:
    """Flatten one companyfacts document into rows, one per reported value."""
    gaap = payload.get("facts", {}).get("us-gaap", {})
    rows = []
    for concept in CONCEPTS:
        for unit, entries in gaap.get(concept, {}).get("units", {}).items():
            for e in entries:
                if e.get("form") not in FORMS or "filed" not in e or "end" not in e:
                    continue
                rows.append({
                    "ticker": ticker,
                    "concept": concept,
                    "unit": unit,
                    "period_start": e.get("start"),
                    "period_end": e["end"],
                    "accession": e.get("accn", ""),
                    "value": e.get("val"),
                    "fiscal_year": e.get("fy"),
                    "fiscal_period": e.get("fp"),
                    "form": e["form"],
                    "filed": e["filed"],
                    "ingested_at": ingested_at,
                })
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(rows)
    df["period_start"] = df["period_start"].fillna("")
    return df[COLUMNS]


def fetch_company(session: requests.Session, cik: int, ticker: str, ingested_at: str) -> pd.DataFrame:
    resp = session.get(COMPANYFACTS_URL.format(cik=cik), timeout=60)
    time.sleep(SEC_REQUEST_DELAY_SECONDS)
    if resp.status_code == 404:
        log.info("no companyfacts for %s", ticker)
        return pd.DataFrame(columns=COLUMNS)
    resp.raise_for_status()
    return parse_companyfacts(resp.json(), ticker, ingested_at)


def run(tickers: list[str]) -> int:
    if not SEC_USER_AGENT:
        log.warning("SEC_USER_AGENT secret is not set; SEC refuses anonymous clients. Skipping.")
        return 0
    ingested_at = datetime.now(timezone.utc).isoformat()
    session = _session()
    ciks = cik_map(session)
    parts, missing = [], []
    for t in tickers:
        cik = ciks.get(_sec_key(t))
        if cik is None:
            missing.append(t)
            continue
        parts.append(fetch_company(session, cik, t, ingested_at))
    if missing:
        log.warning("no CIK for %d tickers: %s", len(missing), ", ".join(missing[:20]))
    new = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)

    existing = pd.read_parquet(FUNDAMENTALS_PATH) if FUNDAMENTALS_PATH.exists() else None
    merged = upsert(existing, new, KEYS, "ingested_at")
    write_parquet_atomic(merged, FUNDAMENTALS_PATH)
    log.info("fundamentals rows: %d", len(merged))
    return len(merged)
