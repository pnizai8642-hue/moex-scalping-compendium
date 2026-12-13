"""Run the five configs on another ticker without writing to results/."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moex_scalping.runner import RunSpec, run_spec  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--timeframe", default=None)
    parser.add_argument("--costs", default=None)
    args = parser.parse_args()
    rows = []
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        spec = RunSpec.from_yaml(path)
        spec = replace(
            spec,
            ticker=args.ticker.upper(),
            timeframe=args.timeframe or spec.timeframe,
            costs=args.costs or spec.costs,
        )
        payload = run_spec(spec, write=False)
        oos = payload.get("out_of_sample", {})
        rows.append(
            (
                spec.strategy,
                payload["full"]["n_trades"],
                oos.get("n_trades", 0),
                oos.get("sharpe_ratio", float("nan")),
                oos.get("total_return", float("nan")),
            )
        )
    print("| strategy | trades | trades_oos | sharpe_oos | return_oos |")
    print("|---|---:|---:|---:|---:|")
    for strategy, trades, trades_oos, sharpe, ret in rows:
        print(f"| {strategy} | {trades} | {trades_oos} | {sharpe:.2f} | {ret:.2%} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
