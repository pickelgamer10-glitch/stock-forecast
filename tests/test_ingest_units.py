import pandas as pd

from stockforecast import storage
from stockforecast.fundamentals import parse_companyfacts
from stockforecast.prices import normalize
from stockforecast.universe import build_membership, member_mask, parse_constituents


CONSTITUENTS_HTML = """<html><body><table id="constituents">
<tr><th>Symbol</th><th>Security</th><th>GICS Sector</th></tr>
<tr><td>AAPL</td><td>Apple Inc.</td><td>X</td></tr>
<tr><td>BRK.B</td><td>Berkshire Hathaway</td><td>X</td></tr>
<tr><td>AAPL</td><td>Apple Inc.</td><td>X</td></tr>
</table></body></html>"""


def test_constituents_parser_normalizes_and_dedupes():
    df = parse_constituents(CONSTITUENTS_HTML)
    assert df["ticker"].tolist() == ["AAPL", "BRK-B"]


def test_companyfacts_parser_keeps_only_annual_or_quarterly_forms():
    payload = {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [
        {"end": "2024-03-31", "start": "2024-01-01", "val": 5, "accn": "1",
         "fy": 2024, "fp": "Q1", "form": "10-Q", "filed": "2024-05-01"},
        {"end": "2024-03-31", "start": "2024-01-01", "val": 5, "accn": "2",
         "fy": 2024, "fp": "Q1", "form": "8-K", "filed": "2024-04-01"},
    ]}}}}}
    df = parse_companyfacts(payload, "AAA", "2024-05-02T00:00:00+00:00")
    assert len(df) == 1
    assert df["form"].iloc[0] == "10-Q"


def test_price_normalizer_handles_wide_yfinance_frame():
    idx = pd.to_datetime(["2024-01-02", "2024-01-03"])
    cols = pd.MultiIndex.from_product([["AAA"], ["Open", "High", "Low", "Close", "Adj Close", "Volume"]])
    raw = pd.DataFrame([[1, 2, 0.5, 1.5, 1.4, 100]] * 2, index=idx, columns=cols)
    out = normalize(raw, ["AAA", "BBB"], "2024-01-04T00:00:00+00:00")
    assert set(out["ticker"]) == {"AAA"}
    assert len(out) == 2
    assert {"close", "ret"}.issubset(out.columns)


def test_upsert_keeps_latest_ingestion_for_same_key():
    old = pd.DataFrame([{"date": "2024-01-02", "ticker": "AAA", "close": 1.0,
                         "ingested_at": "2024-01-03T00:00:00+00:00"}])
    new = pd.DataFrame([{"date": "2024-01-02", "ticker": "AAA", "close": 1.1,
                         "ingested_at": "2024-01-04T00:00:00+00:00"}])
    merged = storage.upsert(old, new, ["date", "ticker"], "ingested_at")
    assert len(merged) == 1
    assert merged["close"].iloc[0] == 1.1


def test_fundamentals_lookup_maps_dash_tickers_to_sec_form():
    from stockforecast.fundamentals import _sec_key
    assert _sec_key("BRK-B") == "BRK.B"
    assert _sec_key("AAPL") == "AAPL"


def test_membership_is_dated_follows_renames_and_keeps_removed_companies():
    intervals = pd.DataFrame([("FB", "2013-12-23", "2022-06-09"), ("META", "2022-06-09", None),
                              ("OLD", "2012-01-03", "2020-06-01"), ("GONE", "2000-01-03", "2009-06-01")],
                             columns=["ticker", "start_date", "end_date"])
    changes = pd.DataFrame([("2022-06-09", "remove", "FB", "rename", "META"),
                            ("2022-06-09", "add", "META", "rename", "FB"),
                            ("2020-06-01", "remove", "OLD", "acquired", "X")],
                           columns=["date", "action", "ticker", "reason", "related"])
    m = build_membership(intervals, changes, start="2010-01-01")
    dates = pd.to_datetime(["2011-01-03", "2014-01-02", "2020-05-29", "2020-06-01", "2023-01-03"])
    mask = member_mask(m, dates, ["META", "OLD"])
    assert mask["META"].tolist() == [False, True, True, True, True]
    assert mask["OLD"].tolist() == [False, True, True, False, False]
    assert "GONE" not in set(m["ticker"]) and "FB" not in set(m["ticker"])


def test_news_parser_drops_stale_items_and_unsafe_links():
    from datetime import datetime, timezone
    from stockforecast.news import parse_feed
    item = "<item><title>{}</title><link>{}</link><pubDate>{}</pubDate></item>"
    xml = "<rss><channel>" + "".join([
        item.format("Acme raises outlook after Q3 earnings", "https://x.com/a", "Tue, 29 Dec 2026 12:00:00 +0000"),
        item.format("Old story", "https://x.com/b", "Tue, 01 Dec 2026 12:00:00 +0000"),
        item.format("Bad link", "javascript:alert(1)", "Tue, 29 Dec 2026 12:00:00 +0000"),
    ]) + "</channel></rss>"
    rows = parse_feed(xml.encode(), "ACME", datetime(2026, 12, 30, tzinfo=timezone.utc))
    assert [r["event"] for r in rows] == ["Earnings"]


def test_unfinished_bar_is_dropped_only_while_the_market_may_be_open():
    from datetime import datetime, timezone
    from stockforecast.prices import drop_unfinished
    rows = pd.DataFrame({"date": pd.to_datetime(["2026-12-29", "2026-12-30"])})
    assert len(drop_unfinished(rows, datetime(2026, 12, 30, 16, tzinfo=timezone.utc))) == 1
    assert len(drop_unfinished(rows, datetime(2026, 12, 30, 22, tzinfo=timezone.utc))) == 2
