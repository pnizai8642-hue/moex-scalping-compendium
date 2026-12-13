"""Fetch public ISS 1m candles and cache the 5m bars used by the compendium."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from moex_scalping.data import fetch_to_cache


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--timeframe", default="5m", choices=["5m", "15m", "30m", "1h", "1d"])
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    path = fetch_to_cache(args.ticker, args.timeframe, args.start, args.end)
    print(f"{args.ticker} {args.timeframe}: {path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
