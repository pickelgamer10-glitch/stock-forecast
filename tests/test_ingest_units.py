import pandas as pd

from stockforecast import storage
from stockforecast.fundamentals import parse_companyfacts
from stockforecast.prices import _normalize
from stockforecast.universe import parse_holdings_csv


HOLDINGS = """iShares Russell 1000 ETF
Fund Holdings as of,"Dec 30, 2026"
Inception Date,"May 15, 2000"

Ticker,Name,Sector,Asset Class,Market Value,Weight (%),Notional Value,Quantity,Price,Location,Exchange,Currency
AAPL,APPLE INC,Information Technology,Equity,1,5.0,1,1,1,United States,NASDAQ,USD
CASH_USD,USD CASH,Cash,Cash,1,0.1,1,1,1,United States,-,USD
MSFT,MICROSOFT CORP,Information Technology,Equity,1,4.0,1,1,1,United States,NASDAQ,USD
"""


def test_holdings_parser_skips_preamble_and_non_equity():
    df = parse_holdings_csv(HOLDINGS)
    assert df["ticker"].tolist() == ["AAPL", "MSFT"]


def test_holdings_parser_handles_byte_order_mark():
    df = parse_holdings_csv("\ufeff" + HOLDINGS)
    assert df["ticker"].tolist() == ["AAPL", "MSFT"]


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
    out = _normalize(raw, ["AAA", "BBB"], "2024-01-04T00:00:00+00:00")
    assert set(out["ticker"]) == {"AAA"}
    assert len(out) == 2
    assert {"close", "adj_close"}.issubset(out.columns)


def test_upsert_keeps_latest_ingestion_for_same_key():
    old = pd.DataFrame([{"date": "2024-01-02", "ticker": "AAA", "close": 1.0,
                         "ingested_at": "2024-01-03T00:00:00+00:00"}])
    new = pd.DataFrame([{"date": "2024-01-02", "ticker": "AAA", "close": 1.1,
                         "ingested_at": "2024-01-04T00:00:00+00:00"}])
    merged = storage.upsert(old, new, ["date", "ticker"], "ingested_at")
    assert len(merged) == 1
    assert merged["close"].iloc[0] == 1.1
