import pandas as pd

from stockforecast import storage
from stockforecast.fundamentals import parse_companyfacts
from stockforecast.prices import normalize
from stockforecast.universe import build_membership, member_mask, parse_changes, parse_constituents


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


CHANGES_HTML = """<table id="changes">
<tr><th rowspan="2">Effective Date</th><th colspan="2">Added</th><th colspan="2">Removed</th><th rowspan="2">Reason</th></tr>
<tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr>
<tr><td>June 1, 2020</td><td>NEW</td><td>New Co</td><td>OLD</td><td>Old Co</td><td>x</td></tr>
<tr><td>March 2, 2015</td><td>OLD</td><td>Old Co</td><td></td><td></td><td>x</td></tr>
</table>"""


def test_membership_is_dated_and_keeps_removed_companies():
    m = build_membership(["NEW", "AAA"], parse_changes(CHANGES_HTML), start="2010-01-01")
    dates = pd.to_datetime(["2014-01-02", "2016-01-04", "2020-05-29", "2020-06-01"])
    mask = member_mask(m, dates, ["AAA", "NEW", "OLD"])
    assert mask["AAA"].tolist() == [True] * 4
    assert mask["NEW"].tolist() == [False, False, False, True]
    assert mask["OLD"].tolist() == [False, True, True, False]
