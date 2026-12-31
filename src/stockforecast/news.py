"""Headlines for the live universe, scored for tone with FinBERT on CPU.

News is shown beside the forecasts and is not a model input: no free source offers
a dated archive, so its value cannot be backtested. Each headline is stored with
the time it was first seen, which builds that archive from now on.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import pandas as pd
import requests

from . import universe
from .config import NEWS_DIR, USER_AGENT
from .storage import write_parquet_atomic

log = logging.getLogger(__name__)
FEED = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={}&region=US&lang=en-US"
MODEL = "ProsusAI/finbert"
KEEP_DAYS = 7
COLUMNS = ["ticker", "id", "title", "link", "published", "event", "tone", "first_seen"]

EVENTS = [
    ("Earnings", r"\b(earnings|eps|quarterly|q[1-4]|results|revenue|profit)\b"),
    ("Guidance", r"\b(guidance|outlook|forecasts?|raises? (its )?(full|view)|cuts? (its )?(full|view))\b"),
    ("Deal", r"\b(acquir\w+|merger|takeover|buyout|to buy|stake|spin-?off)\b"),
    ("Legal", r"\b(lawsuit|sues?|sued|probe|investigat\w+|antitrust|settle\w*|fined?|recall\w*|sec charges)\b"),
    ("Management", r"\b(ceo|cfo|chief executive|steps down|resigns?|appoints?|names new)\b"),
    ("Analyst", r"\b(upgrades?d?|downgrades?d?|price target|analysts?|overweight|underweight|buy rating)\b"),
    ("Product", r"\b(launch\w*|unveils?|fda|approval|trial|rollout)\b"),
]


def classify(title: str) -> str:
    return next((name for name, pat in EVENTS if re.search(pat, title.lower())), "Other")


def parse_feed(xml: bytes, ticker: str, now: datetime) -> list[dict]:
    rows = []
    for item in ET.fromstring(xml).iter("item"):
        title, link = (item.findtext("title") or "").strip(), (item.findtext("link") or "").strip()
        try:
            when = parsedate_to_datetime(item.findtext("pubDate") or "").astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        # Only web links are kept: these are rendered as links on a public page.
        if not title or not link.startswith(("https://", "http://")):
            continue
        if when > now + timedelta(hours=1) or when < now - timedelta(days=KEEP_DAYS):
            continue
        rows.append({"ticker": ticker, "id": hashlib.sha1(title.lower().encode()).hexdigest()[:16],
                     "title": title[:300], "link": link, "published": when.isoformat(timespec="seconds"),
                     "event": classify(title), "first_seen": now.isoformat(timespec="seconds")})
    return rows


def tone(titles: list[str]) -> list[float]:
    """P(positive) - P(negative) for each headline."""
    from transformers import pipeline
    clf = pipeline("text-classification", model=MODEL, top_k=None, device=-1)
    out = []
    for scores in clf(titles, batch_size=32, truncation=True, max_length=96):
        s = {x["label"].lower(): x["score"] for x in scores}
        out.append(round(s["positive"] - s["negative"], 4))
    return out


def load(since: datetime | None = None) -> pd.DataFrame:
    files = sorted(NEWS_DIR.glob("*.parquet"))
    if since is not None:
        files = [f for f in files if f.stem >= since.strftime("%Y-%m")]
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame(columns=COLUMNS)


def run() -> None:
    now = datetime.now(timezone.utc)
    u = universe.load_universe()
    tickers = u.loc[u["eligible"], "ticker"].tolist()
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    rows, failed = [], 0
    for t in tickers:
        try:
            r = session.get(FEED.format(t), timeout=20)
            r.raise_for_status()
            rows += parse_feed(r.content, t, now)
        except (requests.RequestException, ET.ParseError) as exc:
            failed += 1
            if failed <= 3:
                log.warning("news feed failed for %s: %s", t, exc)
            if failed > 40 and not rows:
                raise RuntimeError("news feed is refusing requests") from exc
        time.sleep(0.4)
    new = pd.DataFrame(rows, columns=[c for c in COLUMNS if c != "tone"]).drop_duplicates(["ticker", "id"])
    old = load(now - timedelta(days=KEEP_DAYS + 31))
    if len(old):
        seen = pd.MultiIndex.from_frame(old[["ticker", "id"]])
        new = new[~pd.MultiIndex.from_frame(new[["ticker", "id"]]).isin(seen)]
    log.info("news: %d new headlines, %d of %d feeds failed", len(new), failed, len(tickers))
    if new.empty:
        return
    unique = new.drop_duplicates("id")
    new = new.assign(tone=new["id"].map(dict(zip(unique["id"], tone(unique["title"].tolist())))))
    path = NEWS_DIR / f"{now:%Y-%m}.parquet"
    if path.exists():
        new = pd.concat([pd.read_parquet(path), new], ignore_index=True)
    write_parquet_atomic(new[COLUMNS], path)
