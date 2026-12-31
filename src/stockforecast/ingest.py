"""Command-line entry point: python -m stockforecast.ingest <job> [options]."""

from __future__ import annotations

import argparse
import logging
from datetime import date

from . import fundamentals, prices, universe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stockforecast.ingest")
    sub = parser.add_subparsers(dest="job", required=True)
    sub.add_parser("universe", help="rebuild the market-cap-filtered universe")
    p = sub.add_parser("prices", help="fetch daily prices for the universe")
    p.add_argument("--start", type=date.fromisoformat, default=None,
                   help="backfill start date (YYYY-MM-DD); default is a short lookback")
    sub.add_parser("fundamentals", help="fetch SEC companyfacts for the universe")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.job == "universe":
        df = universe.run()
        logging.info("wrote universe with %d tickers", len(df))
    elif args.job == "prices":
        tickers = universe.load_universe()["ticker"].tolist()
        written = prices.run(tickers, start=args.start)
        logging.info("updated partitions: %s", ", ".join(written) or "none")
    elif args.job == "fundamentals":
        tickers = universe.load_universe()["ticker"].tolist()
        fundamentals.run(tickers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
