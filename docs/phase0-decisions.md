# Phase 0: Decisions

Status: approved by the owner. No models or pipelines are built yet.

## Scope

- **Purpose:** personal research tool that ranks US stocks for 7-day, 30-day, and 1-year horizons, with an analysis window to review past predictions.
- **Not financial advice.** Every prediction is logged once and graded later. Results are reported net of estimated costs.

## Universe

- US-listed common stocks with market capitalization of at least **$25B**.
- Re-check market cap on every run, since caps change.
- Candidate list: S&P 500 constituents from a free public table (Wikipedia), filtered by market cap. Chosen over an index-fund holdings file, which was not reachable from the build.
- Limitation: companies above $25B that are not in the S&P 500 are excluded.
- Expected size: roughly 400 to 500 names.

## Data sources (free only)

| Data | Source | Notes |
|---|---|---|
| Daily adjusted prices | yfinance (prototype), Stooq (backup) | Unofficial sources; validate against a second source periodically |
| Fundamentals | SEC EDGAR | Use filing date as the availability date (point-in-time) |
| Macro | FRED | Rates, CPI, unemployment, yield curve, VIX |
| Earnings calendar | Free public calendars | Confirm one source is stable before relying on it |
| Insider transactions | SEC EDGAR Form 4 | |
| News | Free RSS feeds and free-tier news APIs | Timestamp at publication; deduplicate |

## News tagging

- **Decision:** start with a free local sentiment model (FinBERT) running on GitHub Actions CPU.
- **Deferred:** LLM-based event tagging (paid API). Revisit only if the owner approves a paid budget.

## Infrastructure

- **Repository:** `pickelgamer10-glitch/stock-forecast`, **public**.
- **Scheduled jobs:** GitHub Actions (free for public repos).
  - Daily: prices and market cap refresh.
  - Weekly: fundamentals and insider data.
  - Hourly or daily: news ingestion and sentiment scoring.
  - Monthly: model retraining.
- **Storage:** compressed Parquet files committed to the repo, or stored as workflow artifacts. Keep data small.
- **Dashboard:** static site on GitHub Pages, built from the latest result files.
- **Secrets:** API keys stored only as GitHub Actions secrets. Never committed.
- **Compute:** CPU only. No GPU or local resources required.

## Visibility tradeoff (accepted by owner)

Because the repository is public, the code, universe rules, and every published pick are visible to anyone. API keys are not exposed.

## Evaluation rules

- Point-in-time data only.
- Survivorship-free universe.
- Walk-forward validation with purge gaps for overlapping labels.
- Net-of-cost reporting only.
- Every live prediction logged once and never edited. Graded when its horizon ends.
- A model is trusted only after beating simple baselines out of sample, net of costs, and after a 3 to 6 month paper track record.

## Next phase

**Phase 1:** data ingestion and point-in-time storage for prices and fundamentals, running in GitHub Actions.
