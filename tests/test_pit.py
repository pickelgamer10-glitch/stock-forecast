import pandas as pd

from stockforecast.pit import known_as_of, latest_per_concept


def _fact(**kw):
    base = {
        "ticker": "AAA", "concept": "Revenues", "unit": "USD",
        "period_start": "2024-01-01", "period_end": "2024-03-31",
        "accession": "0001", "value": 100.0, "fiscal_year": 2024,
        "fiscal_period": "Q1", "form": "10-Q", "filed": "2024-05-01",
        "ingested_at": "2024-05-02T00:00:00+00:00",
    }
    base.update(kw)
    return base


def test_value_not_visible_before_filing_date():
    facts = pd.DataFrame([_fact()])
    assert known_as_of(facts, "2024-04-30").empty
    assert len(known_as_of(facts, "2024-05-01")) == 1


def test_restatement_visible_only_after_its_filing():
    original = _fact(value=100.0, filed="2024-05-01", accession="A")
    restated = _fact(value=110.0, filed="2024-08-01", accession="B", form="10-Q/A")
    facts = pd.DataFrame([original, restated])

    assert known_as_of(facts, "2024-06-01")["value"].iloc[0] == 100.0
    assert known_as_of(facts, "2024-09-01")["value"].iloc[0] == 110.0


def test_latest_period_wins_per_concept():
    q1 = _fact(period_start="2024-01-01", period_end="2024-03-31", value=100.0, filed="2024-05-01")
    q2 = _fact(period_start="2024-04-01", period_end="2024-06-30", value=120.0,
               filed="2024-08-01", accession="0002", fiscal_period="Q2")
    facts = pd.DataFrame([q1, q2])

    assert latest_per_concept(facts, "2024-06-01")["value"].iloc[0] == 100.0
    assert latest_per_concept(facts, "2024-09-01")["value"].iloc[0] == 120.0


def test_no_future_data_leaks_into_as_of_snapshot():
    future = _fact(period_end="2025-03-31", filed="2025-05-01", value=999.0, accession="F")
    facts = pd.DataFrame([future])
    assert latest_per_concept(facts, "2024-12-31").empty
