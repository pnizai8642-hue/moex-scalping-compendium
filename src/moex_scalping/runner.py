"""Run one strategy on cached MOEX bars with explicit stock costs."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from exchange.backtest.engine import BacktestConfig, BacktestResult, InstrumentSpec, run_backtest
from exchange.backtest.metrics import performance_metrics
from exchange.core.timeframe import empirical_bars_per_year
from exchange.execution.assumptions import ExecutionAssumptions
from exchange.execution.costs import (
    CommissionModel,
    CostModel,
    ImpactModel,
    SlippageModel,
    SpreadModel,
)
from exchange.strategies import base

from moex_scalping import strategies as _strategies  # noqa: F401  (registration)
from moex_scalping.data import load_bars

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def stock_costs(level: str = "base") -> ExecutionAssumptions:
    """A transparent equity cost model, in basis points of notional.

    MOEX equity commissions are charged as a percentage, not per contract, so
    the futures-oriented defaults in the engine are inappropriate for TQBR
    shares. The three points are deliberately simple and easy to stress.
    """
    if level == "frictionless":
        return ExecutionAssumptions(
            costs=CostModel(),
            fill_timing="next_open",
            latency_bars=0,
            allow_partial_fills=False,
            label="frictionless",
        )
    if level == "base":
        costs = CostModel(
            commission=CommissionModel(bps_of_notional=5.0),
            spread=SpreadModel(half_spread_bps=3.0),
            slippage=SlippageModel(bps=2.0, volatility_multiple=0.05),
            impact=ImpactModel(coefficient=0.10, max_participation=0.02),
        )
        latency = 0
    elif level == "conservative":
        costs = CostModel(
            commission=CommissionModel(bps_of_notional=5.0),
            spread=SpreadModel(half_spread_bps=6.0),
            slippage=SlippageModel(bps=4.0, volatility_multiple=0.10),
            impact=ImpactModel(coefficient=0.30, max_participation=0.01),
        )
        latency = 1
    elif level == "stressed":
        costs = CostModel(
            commission=CommissionModel(bps_of_notional=5.0),
            spread=SpreadModel(half_spread_bps=12.0),
            slippage=SlippageModel(bps=8.0, volatility_multiple=0.20),
            impact=ImpactModel(coefficient=0.80, max_participation=0.005),
        )
        latency = 2
    else:
        raise ValueError(f"unknown cost level {level!r}")
    return ExecutionAssumptions(
        costs=costs,
        fill_timing="next_open",
        latency_bars=latency,
        allow_partial_fills=True,
        label=f"stock_{level}",
    )


@dataclass(frozen=True)
class RunSpec:
    name: str
    ticker: str
    timeframe: str
    start: str
    end: str
    strategy: str
    params: dict[str, Any] = field(default_factory=dict)
    initial_cash: float = 100_000.0
    costs: str = "base"
    oos_from: str | None = None
    multiplier: float = 1.0
    tick_size: float = 0.01
    fractional: bool = True
    allow_short: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunSpec:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(payload, dict):
            raise ValueError(f"{path} must contain a mapping")
        backtest = payload.get("backtest") or {}
        if not isinstance(backtest, dict):
            raise ValueError("backtest must be a mapping")
        return cls(
            name=str(payload["name"]),
            ticker=str(payload["ticker"]).upper(),
            timeframe=str(payload["timeframe"]),
            start=str(payload["start"]),
            end=str(payload["end"]),
            strategy=str(payload["strategy"]),
            params=dict(payload.get("params") or {}),
            initial_cash=float(backtest.get("initial_cash", 100_000.0)),
            costs=str(backtest.get("costs", "base")),
            oos_from=backtest.get("oos_from"),
            multiplier=float(backtest.get("multiplier", 1.0)),
            tick_size=float(backtest.get("tick_size", 0.01)),
            fractional=bool(backtest.get("fractional", True)),
            allow_short=bool(backtest.get("allow_short", True)),
        )


def _slice_range(
    result: BacktestResult,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> BacktestResult:
    mask = pd.Series(True, index=result.equity.index)
    if start is not None:
        mask &= result.equity.index >= start
    if end is not None:
        mask &= result.equity.index < end
    if not mask.any():
        raise ValueError(f"empty result slice: {start} .. {end}")

    orders = result.orders
    if not orders.empty and "timestamp" in orders:
        stamps = pd.to_datetime(orders["timestamp"], errors="coerce", utc=True)
        keep = pd.Series(True, index=orders.index)
        if start is not None:
            keep &= stamps >= start
        if end is not None:
            keep &= stamps < end
        orders = orders.loc[keep]
    trades = result.trades
    if not trades.empty and "exit_time" in trades:
        stamps = pd.to_datetime(trades["exit_time"], errors="coerce", utc=True)
        keep = pd.Series(True, index=trades.index)
        if start is not None:
            keep &= stamps >= start
        if end is not None:
            keep &= stamps < end
        trades = trades.loc[keep]
    return replace(
        result,
        equity=result.equity.loc[mask],
        cash=result.cash.loc[mask],
        position=result.position.loc[mask],
        marks=result.marks.loc[mask],
        orders=orders,
        trades=trades,
    )


def _metrics(result: BacktestResult, bars: pd.DataFrame) -> dict[str, Any]:
    annualisation = empirical_bars_per_year(bars.index)
    payload = performance_metrics(result, periods_per_year=annualisation).to_dict()
    payload["annualisation"] = annualisation
    payload["n_bars"] = len(result.equity)
    return payload


def run_spec(spec: RunSpec, *, write: bool = True) -> dict[str, Any]:
    bars = load_bars(spec.ticker, spec.timeframe)
    bars = bars.loc[pd.Timestamp(spec.start, tz="UTC") : pd.Timestamp(spec.end, tz="UTC")]
    if bars.empty:
        raise ValueError(f"{spec.ticker}: no bars in {spec.start}..{spec.end}")
    if spec.strategy not in base.available():
        raise ValueError(
            f"unknown strategy {spec.strategy!r}; available: {', '.join(base.available())}"
        )
    strategy = base.build(spec.strategy, **spec.params)
    strategy.check_causality(bars.iloc[: min(len(bars), 800)])

    config = BacktestConfig(
        initial_cash=spec.initial_cash,
        instrument=InstrumentSpec(
            symbol=spec.ticker,
            multiplier=spec.multiplier,
            tick_size=spec.tick_size,
            allow_short=spec.allow_short,
            allow_fractional=spec.fractional,
        ),
        execution=stock_costs(spec.costs),
        annualisation=empirical_bars_per_year(bars.index),
    )
    result = run_backtest(bars, strategy.positions(bars), config=config, symbol=spec.ticker)
    if not result.valid:
        raise RuntimeError("the run used assumptions that admit lookahead")

    full = _metrics(result, bars)
    payload: dict[str, Any] = {
        "name": spec.name,
        "ticker": spec.ticker,
        "timeframe": spec.timeframe,
        "strategy": spec.strategy,
        "params": dict(strategy.params),
        "costs": spec.costs,
        "period": {"start": str(bars.index.min()), "end": str(bars.index.max())},
        "full": full,
    }
    if spec.oos_from:
        split = pd.Timestamp(spec.oos_from, tz="UTC")
        payload["in_sample"] = _metrics(_slice_range(result, end=split), bars.loc[:split])
        payload["out_of_sample"] = _metrics(_slice_range(result, start=split), bars.loc[split:])

    if write:
        RESULTS.mkdir(parents=True, exist_ok=True)
        result.trades.to_csv(RESULTS / f"{spec.name}_trades.csv", index=False)
        result.equity.rename("equity").to_csv(RESULTS / f"{spec.name}_equity.csv")
        import json

        (RESULTS / f"{spec.name}.json").write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
    return payload


def summary_frame(payloads: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in payloads:
        full = item["full"]
        oos = item.get("out_of_sample", {})
        rows.append(
            {
                "name": item["name"],
                "strategy": item["strategy"],
                "ticker": item["ticker"],
                "tf": item["timeframe"],
                "trades": full.get("n_trades"),
                "return_full": full.get("total_return"),
                "sharpe_full": full.get("sharpe_ratio"),
                "sharpe_is": item.get("in_sample", {}).get("sharpe_ratio"),
                "sharpe_oos": oos.get("sharpe_ratio"),
                "return_oos": oos.get("total_return"),
                "trades_oos": oos.get("n_trades"),
                "dd_oos": oos.get("max_drawdown"),
                "cost_drag_pct": full.get("cost_drag_pct"),
                "valid": full.get("valid"),
            }
        )
    return pd.DataFrame(rows)


def write_summary(payloads: list[dict[str, Any]]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = summary_frame(payloads)
    table.to_csv(RESULTS / "summary.csv", index=False)
    lines = [
        "# Результаты прогонов",
        "",
        "Сгенерировано `python scripts/run_compendium.py`.",
        "",
        "| Конфиг | Стратегия | Тикер | TF | Сделок | Сделок OOS | Sharpe IS | Sharpe OOS | Доходность OOS | Просадка OOS |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in table.iterrows():
        lines.append(
            "| {name} | {strategy} | {ticker} | {tf} | {trades} | {trades_oos} | {sharpe_is:.2f} | "
            "{sharpe_oos:.2f} | {return_oos:.2%} | {dd_oos:.2%} |".format(
                name=row["name"],
                strategy=row["strategy"],
                ticker=row["ticker"],
                tf=row["tf"],
                trades=int(row["trades"] or 0),
                trades_oos=int(row["trades_oos"] or 0),
                sharpe_is=float(row["sharpe_is"] or 0.0),
                sharpe_oos=float(row["sharpe_oos"] or 0.0),
                return_oos=float(row["return_oos"] or 0.0),
                dd_oos=float(row["dd_oos"] or 0.0),
            )
        )
    lines.extend(
        [
            "",
            "Sharpe и доходность — не доказательство преимущества. Это один",
            "предварительно зафиксированный прогон на отложенном периоде;",
            "издержки, проскальзывание и устойчивость к смене режима важнее",
            "самой таблицы.",
        ]
    )
    (RESULTS / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
