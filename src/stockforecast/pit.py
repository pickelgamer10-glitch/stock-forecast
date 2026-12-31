"""Point-in-time queries: what was knowable on a given date.

A value is usable on date D only if it was filed on or before D. Restatements
are handled by keeping the latest filing that existed on D for each period.
"""

from __future__ import annotations

import pandas as pd


def known_as_of(facts: pd.DataFrame, as_of: pd.Timestamp | str) -> pd.DataFrame:
    """Latest known value per (ticker, concept, period), using only filings on or before as_of."""
    cutoff = pd.Timestamp(as_of)
    filed = pd.to_datetime(facts["filed"])
    visible = facts[filed <= cutoff].copy()
    visible["filed"] = pd.to_datetime(visible["filed"])
    visible = visible.sort_values("filed")
    return visible.drop_duplicates(
        subset=["ticker", "concept", "unit", "period_start", "period_end"], keep="last"
    )


def latest_per_concept(facts: pd.DataFrame, as_of: pd.Timestamp | str) -> pd.DataFrame:
    """For each (ticker, concept), the value for the most recent period end known on as_of."""
    known = known_as_of(facts, as_of)
    known = known.sort_values("period_end")
    return known.drop_duplicates(subset=["ticker", "concept"], keep="last")
