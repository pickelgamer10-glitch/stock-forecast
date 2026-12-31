"""Command line: python -m stockforecast.ingest <job>."""

from __future__ import annotations

import argparse
import logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stockforecast.ingest")
    parser.add_argument("job", choices=["universe", "prices", "fundamentals", "news",
                                        "train", "predict", "site"])
    job = parser.parse_args(argv).job
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Imported per job so that, for example, a price update does not need the ML packages.
    from . import universe
    if job == "universe":
        universe.run()
    elif job == "prices":
        from . import prices
        live = universe.load_universe()["ticker"].tolist()
        ever = sorted(set(live) | set(universe.load_membership()["ticker"]))
        prices.run(ever, live)
        prices.run_market()
    elif job == "fundamentals":
        from . import fundamentals
        ever = sorted(set(universe.load_universe()["ticker"]) | set(universe.load_membership()["ticker"]))
        fundamentals.run(ever)
    elif job == "news":
        from . import news
        news.run()
    elif job == "train":
        from . import train
        train.run()
    elif job == "predict":
        from . import predict
        predict.run()
    elif job == "site":
        from . import site
        site.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
