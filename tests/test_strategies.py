"""Causality, session and crafted-setup tests for the five rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from exchange.strategies import base

from moex_scalping import strategies as _strategies  # noqa: F401

NAMES = (
    "scalp_box_breakout",
    "scalp_bb_squeeze_breakout",
    "scalp_bb_reversal",
    "scalp_liquidation_sweep",
    "scalp_level_consolidation_impulse",
    "scalp_band_cross_consolidation_impulse",
)


def _frame(close: np.ndarray, *, half_range: float = 0.2, volume: np.ndarray | None = None) -> pd.DataFrame:
    index = pd.date_range("2026-01-05 07:00", periods=len(close), freq="5min", tz="UTC")
    index.name = "timestamp"
    close = np.asarray(close, dtype=float)
    open_ = np.r_[close[0], close[:-1]]
    if volume is None:
        volume = np.full(len(close), 1000.0)
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + half_range,
            "low": np.minimum(open_, close) - half_range,
            "close": close,
            "volume": volume,
        },
        index=index,
    )


def _quiet(n: int = 300, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.15, n))
    return _frame(close)


@pytest.mark.parametrize("name", NAMES)
def test_strategies_are_causal(name: str) -> None:
    bars = _quiet()
    strategy = base.build(name, flat_at="")
    full = strategy.positions(bars)
    assert len(full) == len(bars)
    assert not full.isna().any()
    for cut in (120, 240):
        prefix = strategy.positions(bars.iloc[:cut])
        assert np.allclose(full.iloc[:cut].to_numpy(), prefix.to_numpy(), equal_nan=True)


@pytest.mark.parametrize("name", NAMES)
def test_strategies_stay_flat_outside_the_session(name: str) -> None:
    bars = _quiet(400)
    strategy = base.build(name, flat_at="18:40")
    positions = strategy.positions(bars)
    local = bars.index.tz_convert("Europe/Moscow")
    after_close = (local.hour * 60 + local.minute) >= 18 * 60 + 40
    assert (positions[after_close] == 0).all()


def test_box_breakout_enters_after_the_box_breaks() -> None:
    close = np.r_[np.full(100, 100.0), 103.0, 103.4, 103.8]
    bars = _frame(
        close,
        half_range=0.05,
        volume=np.r_[np.full(100, 1000.0), 5000.0, 5000.0, 5000.0],
    )
    positions = base.build("scalp_box_breakout", flat_at="", trend_window=0).positions(bars)
    assert positions.iloc[99] == 0.0
    assert positions.iloc[100] == 1.0


def test_bollinger_reversal_waits_for_the_reclaim() -> None:
    close = 100.0 + 0.4 * np.sin(np.arange(180) / 3.0)
    close = np.r_[close, 95.0, 97.0, 98.5]
    bars = _frame(close, half_range=0.3)
    positions = base.build(
        "scalp_bb_reversal", flat_at="", rsi_low=35.0, trend_window=0
    ).positions(bars)
    assert positions.iloc[180] == 0.0
    assert positions.iloc[181] == 0.0
    assert positions.iloc[182] == 1.0


def test_band_cross_consolidation_trades_the_impulse_out_of_the_box() -> None:
    close = np.r_[np.full(100, 100.0), 98.5, 98.4, 98.5, 98.6, 98.5, 100.0]
    bars = _frame(close, half_range=0.2)
    positions = base.build(
        "scalp_band_cross_consolidation_impulse",
        flat_at="",
        trend_window=0,
        squeeze_filter="off",
        cross_mode="close",
        consol_bars=4,
        cross_lookback=2,
        consol_atr=3.0,
        touch_atr=2.0,
        buffer_atr=0.0,
    ).positions(bars)
    assert positions.iloc[-1] == 1.0


def test_liquidation_sweep_shorts_a_failed_break_above_the_swing() -> None:
    close = np.full(80, 100.0)
    bars = _frame(close, half_range=0.5)
    bars.iloc[60:80, bars.columns.get_loc("high")] = 100.5
    bars.iloc[79, bars.columns.get_loc("high")] = 100.8
    bars.iloc[79, bars.columns.get_loc("close")] = 100.2
    positions = base.build("scalp_liquidation_sweep", flat_at="", trend_window=0).positions(bars)
    assert positions.iloc[78] == 0.0
    assert positions.iloc[79] == -1.0
