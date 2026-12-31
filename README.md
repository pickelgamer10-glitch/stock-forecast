# stock-forecast

Ranks S&P 500 companies worth at least $25B by expected performance against the average large stock, over 7 days, 30 days and 1 year. It logs every forecast and grades it later. Not financial advice.

**Dashboard:** https://pickelgamer10-glitch.github.io/stock-forecast/

## Current finding

**No horizon has a proven edge.** In walk-forward tests, top-ranked stocks beat the average about half the time. The dashboard shows this next to every list. Use the lists for research, not as buy signals, unless the live track record says otherwise.

## How it fits together

| Step | Code | Runs |
|---|---|---|
| Company list and dated index membership | `universe.py` | Sundays |
| Prices | `prices.py` | Morning after each trading day |
| Headlines, scored by FinBERT | `news.py` | Morning after each trading day |
| Forecast, logged once | `predict.py` | Morning after each trading day |
| Dashboard and grading | `site.py`, `grade.py`, `site/index.html` | Morning after each trading day |
| Walk-forward test and retraining | `train.py`, `backtest.py`, `panel.py` | First Saturday of the month |
| SEC filings | `fundamentals.py` | First Saturday of the month, if a contact is set |

All of it runs in `.github/workflows/pipeline.yml`. To run steps by hand, open Actions, choose "pipeline", and list the jobs in order, for example `prices news predict site`.

## Rules that keep results honest

- A signal from day t trades at the close of day t+1.
- Training labels must end before the test year starts.
- Backtests use index membership as it was on each date, including companies that later left.
- The method is chosen on 2015 to 2022. Later years only check the choice.
- Results are after 10 basis points of cost each way.
- Logged forecasts are never rewritten. Forecasts logged after their entry price are not graded.

`tests/test_no_lookahead.py` checks these.

## Known limits

- Yahoo has no prices for many companies that were bought or failed: 24% of the index in 2015, 2% in 2026. This flatters the backtests.
- A few old tickers now belong to other companies. Dated membership filters most of these out, but not provably all.
- News is not in the model, because no free source has a dated archive to test it on.
- SEC filings are not collected, because the SEC refuses automated clients without a contact address. To enable, add a repository **secret** named `SEC_USER_AGENT` such as `stock-forecast you@example.com`. Use a secret, not a variable: workflow logs here are public. The ranking model does not use filings yet.

## Development

```bash
pip install -r requirements.txt
PYTHONPATH=src pytest -q
```

Index membership data: [fja05680/sp500](https://github.com/fja05680/sp500), MIT License, Copyright (c) 2019-2020 Farrell J. Aultman.
