"""Intraday scalping strategies for volatile MOEX instruments.

The five rules in this module are a small, explicit compendium rather than a
zoo of indicator combinations:

* ``scalp_box_breakout`` - a compressed price box breaks;
* ``scalp_bb_squeeze_breakout`` - a Bollinger squeeze releases through a band;
* ``scalp_bb_reversal`` - a band pierce is rejected and price reclaims the band;
* ``scalp_liquidation_sweep`` - stops/liquidation prices beyond a swing are
  swept and the level is reclaimed;
* ``scalp_level_consolidation_impulse`` - a tight consolidation at a band or a
  swing level resolves with an impulse away from the level.

Every rule is causal: the signal at bar ``t`` uses bars ``0..t`` only, and the
engine executes the resulting target at ``t + delay``. Stops and targets are
checked on closes, not on intrabar highs and lows, so the simulation does not
silently assume a favourable fill inside the bar.

MOEX does not publish a liquidation-price heatmap for stocks or futures. The
liquidation rule therefore models liquidation prices as the stop cluster just
beyond a visible swing extreme, scaled by ATR. The documentation states this
proxy explicitly; it is not exchange liquidation data.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd
from exchange.core.errors import ConfigError
from exchange.strategies.base import Strategy, atr, ema, register, rsi

MSK = "Europe/Moscow"


# ---------------------------------------------------------------------------
# Shared, strictly backward-looking helpers
# ---------------------------------------------------------------------------


def bollinger(
    close: pd.Series, window: int, k: float
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Bollinger bands with a population standard deviation (the usual 20/2)."""
    middle = close.rolling(window, min_periods=window).mean()
    sd = close.rolling(window, min_periods=window).std(ddof=0)
    return middle, middle + k * sd, middle - k * sd


def bandwidth_percentile(
    close: pd.Series, window: int, k: float, lookback: int
) -> pd.Series:
    """Trailing percentile rank of BandWidth, in ``(0, 1]``.

    ``rolling.rank`` uses the window ending at the current bar, so the value
    at ``t`` never sees ``t + 1``. A low value means the bands are compressed
    relative to their own recent history.
    """
    middle, upper, lower = bollinger(close, window, k)
    bandwidth = (upper - lower) / middle.replace(0.0, np.nan)
    return bandwidth.rolling(lookback, min_periods=lookback).rank(pct=True)


def volume_ratio(volume: pd.Series, window: int) -> pd.Series:
    """Volume relative to its trailing average, excluding the current bar."""
    average = volume.rolling(window, min_periods=max(2, window // 2)).mean().shift(1)
    ratio = volume / average.replace(0.0, np.nan)
    return ratio.replace([np.inf, -np.inf], np.nan).fillna(1.0)


def session_mask(bars: pd.DataFrame, flat_at: str, session_open: str = "10:00") -> pd.Series:
    """True while new entries are allowed, false near/after the session close.

    ``flat_at`` is a Moscow wall-clock time such as ``"18:30"``. An empty
    string disables the filter. The default makes the rules intraday by
    construction: a position is closed on the first bar outside the window,
    and no new position is opened there.
    """
    if not flat_at:
        return pd.Series(True, index=bars.index)
    close_minute = _minute_of_day(flat_at, "flat_at")
    open_minute = _minute_of_day(session_open, "session_open")
    if close_minute <= open_minute:
        raise ConfigError("flat_at must be later than session_open")

    index = bars.index
    if not isinstance(index, pd.DatetimeIndex):
        raise ConfigError("intraday strategies need a DatetimeIndex")
    local = index.tz_localize(MSK) if index.tz is None else index.tz_convert(MSK)
    minute = local.hour * 60 + local.minute
    return pd.Series((minute >= open_minute) & (minute < close_minute), index=index)


def _minute_of_day(value: str, name: str) -> int:
    try:
        hour, minute = (int(part) for part in str(value).split(":", 1))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must look like HH:MM, got {value!r}") from exc
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ConfigError(f"{name} must look like HH:MM, got {value!r}")
    return hour * 60 + minute


def _trade_state_machine(
    bars: pd.DataFrame,
    *,
    long_entry: pd.Series,
    short_entry: pd.Series,
    long_stop: pd.Series,
    long_target: pd.Series,
    short_stop: pd.Series,
    short_target: pd.Series,
    max_bars: int,
    cooldown: int,
    tradeable: pd.Series,
    size: float,
    allow_short: bool,
) -> pd.Series:
    """One-position-at-a-time state machine with close-based exits.

    The entry arrays are evaluated at the close of the signal bar. The engine
    fills the target on the next bar, so no intrabar assumption is made here.
    A stop or target is checked on the close; if both are beyond the close in
    the same bar, the close decides, which keeps the rule deterministic.
    """
    close = bars["close"].to_numpy(float)
    n = len(bars)
    long_signal = long_entry.fillna(False).to_numpy(bool)
    short_signal = short_entry.fillna(False).to_numpy(bool) if allow_short else np.zeros(n, bool)
    ls = long_stop.to_numpy(float)
    lt = long_target.to_numpy(float)
    ss = short_stop.to_numpy(float)
    st = short_target.to_numpy(float)
    can_trade = tradeable.fillna(False).to_numpy(bool)

    out = np.zeros(n, dtype=float)
    state = 0
    entry_bar = 0
    stop = np.nan
    target = np.nan
    blocked_until = -1

    for i in range(n):
        if state == 0:
            if i < blocked_until or not can_trade[i]:
                out[i] = 0.0
                continue
            if long_signal[i] and np.isfinite(ls[i]) and np.isfinite(lt[i]):
                state = 1
                entry_bar, stop, target = i, ls[i], lt[i]
            elif short_signal[i] and np.isfinite(ss[i]) and np.isfinite(st[i]):
                state = -1
                entry_bar, stop, target = i, ss[i], st[i]
            out[i] = float(state)
            continue

        exit_now = False
        if not can_trade[i]:
            exit_now = True
        elif state > 0:
            exit_now = close[i] <= stop or close[i] >= target
        else:
            exit_now = close[i] >= stop or close[i] <= target
        if i - entry_bar >= max_bars:
            exit_now = True

        if exit_now:
            state = 0
            stop = target = np.nan
            blocked_until = i + max(1, cooldown)
        out[i] = float(state)

    return (pd.Series(out, index=bars.index) * float(size)).rename("target_position")


def _risk_targets(
    close: pd.Series, stop: pd.Series, target_r: float
) -> pd.Series:
    risk = close - stop
    return close + target_r * risk


def trend_filter(close: pd.Series, window: int) -> tuple[pd.Series, pd.Series]:
    """Return ``(allow_long, allow_short)`` from a trailing EMA.

    ``window <= 0`` disables the filter. The filter is intentionally simple:
    it is a regime switch, not a second entry signal. For a reversal rule it
    means "buy the lower band only while the medium trend is up"; for a
    breakout rule it means "take the break in the direction of the trend".
    """
    if window <= 0:
        allow = pd.Series(True, index=close.index)
        return allow, allow
    line = ema(close, window)
    return close >= line, close <= line


# ---------------------------------------------------------------------------
# 1. Box breakout: a sideways range is broken
# ---------------------------------------------------------------------------


@register
class FwBoxBreakout(Strategy):
    """Trade the first close outside a compressed, low-drift price box."""

    name = "scalp_box_breakout"
    family = "scalping"
    tags = ("scalping", "intraday", "breakout", "range")
    reference = "Box/range breakout, Gerchik and buyhold.ru intraday compendiums (2022-2026)."
    rationale = (
        "A sideways box is a period in which buyers and sellers agree on a "
        "price. The agreement is visible as a narrow range, low drift and "
        "falling volume. When one side finally pays up through the box, the "
        "orders that were resting at its edge become market orders and the "
        "first move is disproportionately large. The rule does not predict "
        "the direction in advance; it requires a close outside the box, which "
        "is the only evidence that the balance has broken."
    )
    defaults: ClassVar[dict[str, Any]] = {
        "box_window": 24,
        "atr_window": 14,
        "max_range_atr": 3.0,
        "max_drift_atr": 2.0,
        "buffer_atr": 0.05,
        "vol_window": 20,
        "vol_mult": 1.1,
        "stop_atr": 1.0,
        "target_r": 2.0,
        "max_bars": 24,
        "cooldown": 6,
        "trend_window": 200,
        "flat_at": "18:40",
        "session_open": "09:10",
        "size": 1.0,
        "allow_short": True,
    }
    param_space: ClassVar[dict[str, list[Any]]] = {
        "box_window": [12, 24, 48],
        "max_range_atr": [2.0, 3.0],
        "target_r": [1.5, 2.0],
        "trend_window": [0, 200],
    }

    def validate(self) -> None:
        if int(self.params["box_window"]) < 5:
            raise ConfigError("box_window must be at least 5 bars")
        if float(self.params["max_range_atr"]) <= 0:
            raise ConfigError("max_range_atr must be positive")
        if float(self.params["stop_atr"]) <= 0:
            raise ConfigError("stop_atr must be positive")
        if int(self.params["max_bars"]) < 1:
            raise ConfigError("max_bars must be at least 1")

    def target_position(self, bars: pd.DataFrame) -> pd.Series:
        close = bars["close"]
        width = int(self.params["box_window"])
        atr_value = atr(bars, int(self.params["atr_window"]))
        box_high = bars["high"].rolling(width, min_periods=width).max().shift(1)
        box_low = bars["low"].rolling(width, min_periods=width).min().shift(1)
        box_range = box_high - box_low
        # Drift is measured inside the box, excluding the signal bar: a large
        # breakout close must not disqualify the box it is breaking out of.
        drift = (close.shift(1) - close.shift(width + 1)).abs()
        setup_atr = atr_value.shift(1)

        compressed = (box_range <= float(self.params["max_range_atr"]) * setup_atr) & (
            drift <= float(self.params["max_drift_atr"]) * setup_atr
        )
        volume_ok = volume_ratio(bars["volume"], int(self.params["vol_window"])) >= float(
            self.params["vol_mult"]
        )
        buffer = float(self.params["buffer_atr"]) * atr_value
        trend_up, trend_down = trend_filter(close, int(self.params["trend_window"]))
        long_entry = compressed & volume_ok & (close > box_high + buffer) & trend_up
        short_entry = compressed & volume_ok & (close < box_low - buffer) & trend_down

        stop_distance = float(self.params["stop_atr"]) * atr_value
        long_stop = close - stop_distance
        short_stop = close + stop_distance
        long_target = _risk_targets(close, long_stop, float(self.params["target_r"]))
        short_target = _risk_targets(close, short_stop, float(self.params["target_r"]))

        return _trade_state_machine(
            bars,
            long_entry=long_entry,
            short_entry=short_entry,
            long_stop=long_stop,
            long_target=long_target,
            short_stop=short_stop,
            short_target=short_target,
            max_bars=int(self.params["max_bars"]),
            cooldown=int(self.params["cooldown"]),
            tradeable=session_mask(
                bars, str(self.params["flat_at"]), str(self.params["session_open"])
            ),
            size=float(self.params["size"]),
            allow_short=bool(self.params["allow_short"]),
        )


# ---------------------------------------------------------------------------
# 2. Bollinger squeeze breakout: volatility compression releases
# ---------------------------------------------------------------------------


@register
class FwBollingerSqueezeBreakout(Strategy):
    """Buy/sell a close outside a band soon after a bandwidth squeeze."""

    name = "scalp_bb_squeeze_breakout"
    family = "scalping"
    tags = ("scalping", "intraday", "breakout", "bollinger", "squeeze")
    reference = "Bollinger (2001), Bollinger on Bollinger Bands; squeeze-breakout rules 2026."
    rationale = (
        "Bollinger BandWidth is a direct measure of realised compression. "
        "Compression is not a direction, but it is a state in which the next "
        "order imbalance has less opposing liquidity to absorb it. A close "
        "outside the band after a low-bandwidth run is the first observable "
        "expansion, and the middle band gives a natural invalidation level. "
        "The rule should be judged on whether expansion persists after costs, "
        "not on the tautology that volatility clusters."
    )
    defaults: ClassVar[dict[str, Any]] = {
        "bb_window": 20,
        "bb_k": 2.0,
        "bw_lookback": 120,
        "squeeze_pct": 0.2,
        "squeeze_bars": 3,
        "trigger_window": 5,
        "atr_window": 14,
        "buffer_atr": 0.05,
        "vol_window": 20,
        "vol_mult": 1.1,
        "stop_atr": 0.0,
        "target_r": 2.0,
        "max_bars": 24,
        "cooldown": 8,
        "trend_window": 200,
        "flat_at": "18:40",
        "session_open": "09:10",
        "size": 1.0,
        "allow_short": True,
    }
    param_space: ClassVar[dict[str, list[Any]]] = {
        "bb_window": [14, 20, 30],
        "squeeze_pct": [0.1, 0.2, 0.3],
        "target_r": [1.5, 2.0],
        "trend_window": [0, 200],
    }

    def validate(self) -> None:
        if int(self.params["bb_window"]) < 5:
            raise ConfigError("bb_window must be at least 5 bars")
        if not 0 < float(self.params["squeeze_pct"]) <= 1:
            raise ConfigError("squeeze_pct must be in (0, 1]")
        if int(self.params["squeeze_bars"]) < 1:
            raise ConfigError("squeeze_bars must be at least 1")
        if float(self.params["stop_atr"]) < 0:
            raise ConfigError("stop_atr cannot be negative")

    def target_position(self, bars: pd.DataFrame) -> pd.Series:
        close = bars["close"]
        middle, upper, lower = bollinger(
            close, int(self.params["bb_window"]), float(self.params["bb_k"])
        )
        bw_pct = bandwidth_percentile(
            close,
            int(self.params["bb_window"]),
            float(self.params["bb_k"]),
            int(self.params["bw_lookback"]),
        )
        squeeze = bw_pct <= float(self.params["squeeze_pct"])
        sustained = (
            squeeze.rolling(int(self.params["squeeze_bars"]), min_periods=int(self.params["squeeze_bars"]))
            .sum()
            .eq(int(self.params["squeeze_bars"]))
        )
        recent = (
            sustained.rolling(int(self.params["trigger_window"]), min_periods=1).max() > 0
        )
        volume_ok = volume_ratio(bars["volume"], int(self.params["vol_window"])) >= float(
            self.params["vol_mult"]
        )
        atr_value = atr(bars, int(self.params["atr_window"]))
        buffer = float(self.params["buffer_atr"]) * atr_value

        trend_up, trend_down = trend_filter(close, int(self.params["trend_window"]))
        long_entry = recent & volume_ok & (close > upper + buffer) & trend_up
        short_entry = recent & volume_ok & (close < lower - buffer) & trend_down

        if float(self.params["stop_atr"]) > 0:
            long_stop = close - float(self.params["stop_atr"]) * atr_value
            short_stop = close + float(self.params["stop_atr"]) * atr_value
        else:
            long_stop = middle
            short_stop = middle
        long_target = _risk_targets(close, long_stop, float(self.params["target_r"]))
        short_target = _risk_targets(close, short_stop, float(self.params["target_r"]))

        return _trade_state_machine(
            bars,
            long_entry=long_entry,
            short_entry=short_entry,
            long_stop=long_stop,
            long_target=long_target,
            short_stop=short_stop,
            short_target=short_target,
            max_bars=int(self.params["max_bars"]),
            cooldown=int(self.params["cooldown"]),
            tradeable=session_mask(
                bars, str(self.params["flat_at"]), str(self.params["session_open"])
            ),
            size=float(self.params["size"]),
            allow_short=bool(self.params["allow_short"]),
        )


# ---------------------------------------------------------------------------
# 3. Bollinger reversal: a pierce is rejected
# ---------------------------------------------------------------------------


@register
class FwBollingerReversal(Strategy):
    """Fade a band pierce only after price closes back inside the band."""

    name = "scalp_bb_reversal"
    family = "scalping"
    tags = ("scalping", "intraday", "reversal", "bollinger")
    reference = "Bollinger band mean-reversion rules, buyhold.ru and smart-lab compendiums."
    rationale = (
        "A close outside a band is a local liquidity imbalance, not yet a "
        "reversal. The tradeable event is the rejection: price trades through "
        "the band, then closes back inside, so the traders who chased the "
        "break are trapped and the market maker has been paid for absorbing "
        "the flow. RSI confirms that the pierce was an extreme rather than a "
        "quiet drift. The rule is deliberately conditional on the reclaim; "
        "fading the first touch without it is a different, much weaker bet."
    )
    defaults: ClassVar[dict[str, Any]] = {
        "bb_window": 20,
        "bb_k": 2.0,
        "rsi_window": 14,
        "rsi_low": 30.0,
        "rsi_high": 70.0,
        "reclaim_bars": 3,
        "min_bw_pct": 0.2,
        "atr_window": 14,
        "stop_atr": 0.5,
        "target_r": 1.5,
        "max_bars": 24,
        "cooldown": 6,
        "trend_window": 200,
        "flat_at": "18:40",
        "session_open": "09:10",
        "size": 1.0,
        "allow_short": True,
    }
    param_space: ClassVar[dict[str, list[Any]]] = {
        "bb_window": [14, 20, 30],
        "rsi_low": [25.0, 30.0, 35.0],
        "target_r": [1.0, 1.5, 2.0],
        "trend_window": [0, 50, 100, 200],
    }

    def validate(self) -> None:
        if not 0 < float(self.params["rsi_low"]) < float(self.params["rsi_high"]) < 100:
            raise ConfigError("require 0 < rsi_low < rsi_high < 100")
        if float(self.params["stop_atr"]) <= 0:
            raise ConfigError("stop_atr must be positive")
        if int(self.params["reclaim_bars"]) < 1:
            raise ConfigError("reclaim_bars must be at least 1")

    def target_position(self, bars: pd.DataFrame) -> pd.Series:
        close = bars["close"]
        _middle, upper, lower = bollinger(
            close, int(self.params["bb_window"]), float(self.params["bb_k"])
        )
        bw_pct = bandwidth_percentile(
            close,
            int(self.params["bb_window"]),
            float(self.params["bb_k"]),
            int(self.params["bb_window"]) * 6,
        )
        rsi_value = rsi(close, int(self.params["rsi_window"]))
        previous_close = close.shift(1)

        touch_long = (bars["low"] <= lower) & (close > lower) & (rsi_value <= float(self.params["rsi_low"]))
        reclaim_long = (
            (previous_close < lower.shift(1))
            & (close > lower)
            & (rsi_value.shift(1) <= float(self.params["rsi_low"]))
        )
        touch_short = (bars["high"] >= upper) & (close < upper) & (rsi_value >= float(self.params["rsi_high"]))
        reclaim_short = (
            (previous_close > upper.shift(1))
            & (close < upper)
            & (rsi_value.shift(1) >= float(self.params["rsi_high"]))
        )

        regime_ok = bw_pct >= float(self.params["min_bw_pct"])
        trend_up, trend_down = trend_filter(close, int(self.params["trend_window"]))
        long_entry = (touch_long | reclaim_long) & regime_ok & trend_up
        short_entry = (touch_short | reclaim_short) & regime_ok & trend_down

        atr_value = atr(bars, int(self.params["atr_window"]))
        recent_low = bars["low"].rolling(int(self.params["reclaim_bars"]), min_periods=1).min()
        recent_high = bars["high"].rolling(int(self.params["reclaim_bars"]), min_periods=1).max()
        long_stop = recent_low - float(self.params["stop_atr"]) * atr_value
        short_stop = recent_high + float(self.params["stop_atr"]) * atr_value
        long_target = _risk_targets(close, long_stop, float(self.params["target_r"]))
        short_target = _risk_targets(close, short_stop, float(self.params["target_r"]))

        return _trade_state_machine(
            bars,
            long_entry=long_entry,
            short_entry=short_entry,
            long_stop=long_stop,
            long_target=long_target,
            short_stop=short_stop,
            short_target=short_target,
            max_bars=int(self.params["max_bars"]),
            cooldown=int(self.params["cooldown"]),
            tradeable=session_mask(
                bars, str(self.params["flat_at"]), str(self.params["session_open"])
            ),
            size=float(self.params["size"]),
            allow_short=bool(self.params["allow_short"]),
        )


# ---------------------------------------------------------------------------
# 4. Liquidation sweep: stop/liquidation cluster beyond a swing is taken
# ---------------------------------------------------------------------------


@register
class FwLiquidationSweep(Strategy):
    """Reclaim a sweep through the stop cluster beyond a visible swing."""

    name = "scalp_liquidation_sweep"
    family = "scalping"
    tags = ("scalping", "intraday", "reversal", "liquidation", "sweep")
    reference = (
        "Liquidity-sweep / stop-hunt literature (Harris, Trading and Exchanges; "
        "BestScalping and CoinXSight guides, 2026)."
    )
    rationale = (
        "Stops and liquidation orders cluster just beyond a level that "
        "everyone can see. When price trades through that band and closes "
        "back inside, the forced flow has been absorbed and the traders who "
        "chased the break are trapped. The reversal is not guaranteed, but "
        "its fuel is observable: a penetration that is deep enough to trigger "
        "the cluster and shallow enough to fail. This implementation models "
        "the cluster as a swing extreme plus an ATR-scaled band because MOEX "
        "does not publish a liquidation heatmap; the proxy is stated, not "
        "hidden."
    )
    defaults: ClassVar[dict[str, Any]] = {
        "swing_window": 30,
        "atr_window": 14,
        "min_penetration_atr": 0.05,
        "max_penetration_atr": 0.6,
        "vol_window": 20,
        "vol_mult": 1.0,
        "stop_atr": 0.5,
        "target_r": 2.0,
        "max_bars": 24,
        "cooldown": 12,
        "trend_window": 200,
        "flat_at": "18:40",
        "session_open": "09:10",
        "size": 1.0,
        "allow_short": True,
    }
    param_space: ClassVar[dict[str, list[Any]]] = {
        "swing_window": [20, 40, 60],
        "max_penetration_atr": [0.4, 0.6, 1.0],
        "target_r": [1.5, 2.0, 2.5],
        "trend_window": [0, 50, 100, 200],
    }

    def validate(self) -> None:
        if int(self.params["swing_window"]) < 5:
            raise ConfigError("swing_window must be at least 5 bars")
        low = float(self.params["min_penetration_atr"])
        high = float(self.params["max_penetration_atr"])
        if low < 0 or high <= low:
            raise ConfigError("require 0 <= min_penetration_atr < max_penetration_atr")

    def target_position(self, bars: pd.DataFrame) -> pd.Series:
        close = bars["close"]
        atr_value = atr(bars, int(self.params["atr_window"]))
        swing_high = bars["high"].rolling(int(self.params["swing_window"]), min_periods=5).max().shift(1)
        swing_low = bars["low"].rolling(int(self.params["swing_window"]), min_periods=5).min().shift(1)
        volume_ok = volume_ratio(bars["volume"], int(self.params["vol_window"])) >= float(
            self.params["vol_mult"]
        )

        low_pen = float(self.params["min_penetration_atr"]) * atr_value
        high_pen = float(self.params["max_penetration_atr"]) * atr_value
        trend_up, trend_down = trend_filter(close, int(self.params["trend_window"]))
        sweep_high = (
            (bars["high"] > swing_high + low_pen)
            & (bars["high"] <= swing_high + high_pen)
            & (close < swing_high)
            & volume_ok
            & trend_down
        )
        sweep_low = (
            (bars["low"] < swing_low - low_pen)
            & (bars["low"] >= swing_low - high_pen)
            & (close > swing_low)
            & volume_ok
            & trend_up
        )

        long_stop = bars["low"] - float(self.params["stop_atr"]) * atr_value
        short_stop = bars["high"] + float(self.params["stop_atr"]) * atr_value
        long_target = _risk_targets(close, long_stop, float(self.params["target_r"]))
        short_target = _risk_targets(close, short_stop, float(self.params["target_r"]))

        return _trade_state_machine(
            bars,
            long_entry=sweep_low,
            short_entry=sweep_high,
            long_stop=long_stop,
            long_target=long_target,
            short_stop=short_stop,
            short_target=short_target,
            max_bars=int(self.params["max_bars"]),
            cooldown=int(self.params["cooldown"]),
            tradeable=session_mask(
                bars, str(self.params["flat_at"]), str(self.params["session_open"])
            ),
            size=float(self.params["size"]),
            allow_short=bool(self.params["allow_short"]),
        )


# ---------------------------------------------------------------------------
# 5. Consolidation at a band/liquidation level, then an impulse
# ---------------------------------------------------------------------------


@register
class FwLevelConsolidationImpulse(Strategy):
    """Trade the impulse out of a tight consolidation sitting on a level."""

    name = "scalp_level_consolidation_impulse"
    family = "scalping"
    tags = ("scalping", "intraday", "reversal", "bollinger", "consolidation")
    reference = (
        "Consolidation-at-level and impulse rules from the same intraday "
        "compendiums; Bollinger (2001) for the band location."
    )
    rationale = (
        "The strongest reversal location is not the first touch of a band or "
        "a swing; it is the place where price stops moving after the touch. "
        "A tight consolidation on the level shows that the aggressive flow "
        "has been absorbed and that both sides have built positions. The "
        "impulse out of that small box is the first evidence of which side "
        "won. Trading the impulse, rather than the touch, gives a defined "
        "invalidation at the consolidation edge and avoids catching a knife."
    )
    defaults: ClassVar[dict[str, Any]] = {
        "bb_window": 20,
        "bb_k": 2.0,
        "swing_window": 60,
        "consol_bars": 8,
        "consol_atr": 1.2,
        "touch_atr": 0.45,
        "buffer_atr": 0.05,
        "atr_window": 14,
        "stop_atr": 0.75,
        "target_r": 2.0,
        "max_bars": 24,
        "cooldown": 8,
        "trend_window": 50,
        "flat_at": "18:40",
        "session_open": "09:10",
        "size": 1.0,
        "allow_short": True,
    }
    param_space: ClassVar[dict[str, list[Any]]] = {
        "consol_bars": [6, 10, 14],
        "touch_atr": [0.2, 0.35, 0.5],
        "target_r": [1.5, 2.0, 2.5],
        "trend_window": [0, 50, 200],
    }

    def validate(self) -> None:
        if int(self.params["consol_bars"]) < 3:
            raise ConfigError("consol_bars must be at least 3")
        if float(self.params["consol_atr"]) <= 0:
            raise ConfigError("consol_atr must be positive")
        if float(self.params["touch_atr"]) < 0:
            raise ConfigError("touch_atr cannot be negative")

    def target_position(self, bars: pd.DataFrame) -> pd.Series:
        close = bars["close"]
        atr_value = atr(bars, int(self.params["atr_window"]))
        _middle, upper, lower = bollinger(
            close, int(self.params["bb_window"]), float(self.params["bb_k"])
        )
        swing_high = bars["high"].rolling(int(self.params["swing_window"]), min_periods=5).max().shift(1)
        swing_low = bars["low"].rolling(int(self.params["swing_window"]), min_periods=5).min().shift(1)

        width = int(self.params["consol_bars"])
        consol_high = bars["high"].rolling(width, min_periods=width).max().shift(1)
        consol_low = bars["low"].rolling(width, min_periods=width).min().shift(1)
        compressed = (consol_high - consol_low) <= float(self.params["consol_atr"]) * atr_value

        touch = float(self.params["touch_atr"]) * atr_value
        support_distance = pd.concat(
            [(consol_low - lower).abs(), (consol_low - swing_low).abs()], axis=1
        ).min(axis=1)
        resistance_distance = pd.concat(
            [(consol_high - upper).abs(), (consol_high - swing_high).abs()], axis=1
        ).min(axis=1)
        at_support = support_distance <= touch
        at_resistance = resistance_distance <= touch

        buffer = float(self.params["buffer_atr"]) * atr_value
        trend_up, trend_down = trend_filter(close, int(self.params["trend_window"]))
        long_entry = compressed & at_support & (close > consol_high + buffer) & trend_up
        short_entry = compressed & at_resistance & (close < consol_low - buffer) & trend_down

        long_stop = consol_low - float(self.params["stop_atr"]) * atr_value
        short_stop = consol_high + float(self.params["stop_atr"]) * atr_value
        long_target = _risk_targets(close, long_stop, float(self.params["target_r"]))
        short_target = _risk_targets(close, short_stop, float(self.params["target_r"]))

        return _trade_state_machine(
            bars,
            long_entry=long_entry,
            short_entry=short_entry,
            long_stop=long_stop,
            long_target=long_target,
            short_stop=short_stop,
            short_target=short_target,
            max_bars=int(self.params["max_bars"]),
            cooldown=int(self.params["cooldown"]),
            tradeable=session_mask(
                bars, str(self.params["flat_at"]), str(self.params["session_open"])
            ),
            size=float(self.params["size"]),
            allow_short=bool(self.params["allow_short"]),
        )


# ---------------------------------------------------------------------------
# 6. Band cross + consolidation + impulse
# ---------------------------------------------------------------------------


@register
class FwBandCrossConsolidationImpulse(Strategy):
    """Cross a band, consolidate on it, then trade the impulse out of the box."""

    name = "scalp_band_cross_consolidation_impulse"
    family = "scalping"
    tags = ("scalping", "intraday", "reversal", "bollinger", "consolidation", "cross")
    reference = (
        "Combines the band-cross location of S-07/S-09 with the consolidation "
        "trigger of S-12; Bollinger (2001) for the bands."
    )
    rationale = (
        "A band cross alone is a one-bar statistical event; it becomes a "
        "tradeable location only when price stops moving there. A tight "
        "consolidation on the band shows that the forced flow has been "
        "absorbed and that both sides have built positions. The impulse out "
        "of that box is the first evidence of which side won. The rule is "
        "deliberately slower than a band fade: it waits for the pause and "
        "then trades the resolution, so the invalidation is the box edge "
        "rather than the original band."
    )
    defaults: ClassVar[dict[str, Any]] = {
        "bb_window": 20,
        "bb_k": 2.0,
        "cross_mode": "close",
        "cross_lookback": 6,
        "bw_lookback": 120,
        "squeeze_pct": 0.20,
        "squeeze_bars": 3,
        "trigger_window": 5,
        "squeeze_filter": "off",
        "consol_bars": 6,
        "consol_atr": 1.6,
        "touch_atr": 0.7,
        "buffer_atr": 0.05,
        "atr_window": 14,
        "direction_mode": "reversal",
        "trend_window": 200,
        "stop_atr": 0.75,
        "target_r": 2.0,
        "max_bars": 24,
        "cooldown": 8,
        "flat_at": "18:40",
        "session_open": "09:10",
        "size": 1.0,
        "allow_short": True,
    }
    param_space: ClassVar[dict[str, list[Any]]] = {
        "direction_mode": ["reversal", "continuation", "impulse"],
        "squeeze_filter": ["off", "require", "veto"],
        "cross_mode": ["close", "touch"],
        "consol_atr": [1.2, 1.6, 2.0],
        "target_r": [1.5, 2.0, 2.5],
    }

    def validate(self) -> None:
        if self.params["cross_mode"] not in {"close", "touch"}:
            raise ConfigError("cross_mode must be 'close' or 'touch'")
        if self.params["direction_mode"] not in {"reversal", "continuation", "impulse"}:
            raise ConfigError("direction_mode must be reversal, continuation or impulse")
        if self.params["squeeze_filter"] not in {"off", "require", "veto"}:
            raise ConfigError("squeeze_filter must be off, require or veto")
        if int(self.params["cross_lookback"]) < 1:
            raise ConfigError("cross_lookback must be at least 1")
        if int(self.params["consol_bars"]) < 3:
            raise ConfigError("consol_bars must be at least 3")
        if float(self.params["consol_atr"]) <= 0:
            raise ConfigError("consol_atr must be positive")
        if float(self.params["touch_atr"]) < 0:
            raise ConfigError("touch_atr cannot be negative")

    def target_position(self, bars: pd.DataFrame) -> pd.Series:
        close = bars["close"]
        atr_value = atr(bars, int(self.params["atr_window"]))
        _middle, upper, lower = bollinger(
            close, int(self.params["bb_window"]), float(self.params["bb_k"])
        )

        if self.params["cross_mode"] == "close":
            cross_lower = close < lower
            cross_upper = close > upper
        else:
            cross_lower = bars["low"] <= lower
            cross_upper = bars["high"] >= upper
        lookback = int(self.params["cross_lookback"])
        width = int(self.params["consol_bars"])
        # The cross must precede the consolidation box: shift by `width` so
        # the wide crossing bar is not part of the compression measurement.
        cross_lower_recent = cross_lower.shift(width).rolling(lookback, min_periods=1).max() > 0
        cross_upper_recent = cross_upper.shift(width).rolling(lookback, min_periods=1).max() > 0

        consol_high = bars["high"].rolling(width, min_periods=width).max().shift(1)
        consol_low = bars["low"].rolling(width, min_periods=width).min().shift(1)
        setup_atr = atr_value.shift(1)
        compressed = (consol_high - consol_low) <= float(self.params["consol_atr"]) * setup_atr

        touch = float(self.params["touch_atr"]) * setup_atr
        band_overlap_lower = (consol_low <= lower + touch) & (consol_high >= lower - touch)
        band_overlap_upper = (consol_high >= upper - touch) & (consol_low <= upper + touch)

        bw_pct = bandwidth_percentile(
            close,
            int(self.params["bb_window"]),
            float(self.params["bb_k"]),
            int(self.params["bw_lookback"]),
        )
        squeeze = bw_pct <= float(self.params["squeeze_pct"])
        sustained = (
            squeeze.rolling(int(self.params["squeeze_bars"]), min_periods=int(self.params["squeeze_bars"]))
            .sum()
            .eq(int(self.params["squeeze_bars"]))
        )
        squeeze_recent = (
            sustained.rolling(int(self.params["trigger_window"]), min_periods=1).max() > 0
        )
        if self.params["squeeze_filter"] == "require":
            cross_lower_recent = cross_lower_recent & squeeze_recent
            cross_upper_recent = cross_upper_recent & squeeze_recent
        elif self.params["squeeze_filter"] == "veto":
            cross_lower_recent = cross_lower_recent & ~squeeze_recent
            cross_upper_recent = cross_upper_recent & ~squeeze_recent

        buffer = float(self.params["buffer_atr"]) * atr_value
        impulse_long = close > consol_high + buffer
        impulse_short = close < consol_low - buffer
        trend_up, trend_down = trend_filter(close, int(self.params["trend_window"]))

        at_lower = cross_lower_recent & band_overlap_lower
        at_upper = cross_upper_recent & band_overlap_upper
        mode = self.params["direction_mode"]
        if mode == "reversal":
            long_location, short_location = at_lower, at_upper
        elif mode == "continuation":
            long_location, short_location = at_upper, at_lower
        else:  # impulse: either side of the band, direction supplied by the break
            long_location = at_lower | at_upper
            short_location = at_lower | at_upper

        long_entry = compressed & long_location & impulse_long & trend_up
        short_entry = compressed & short_location & impulse_short & trend_down

        long_stop = consol_low - float(self.params["stop_atr"]) * atr_value
        short_stop = consol_high + float(self.params["stop_atr"]) * atr_value
        long_target = _risk_targets(close, long_stop, float(self.params["target_r"]))
        short_target = _risk_targets(close, short_stop, float(self.params["target_r"]))

        return _trade_state_machine(
            bars,
            long_entry=long_entry,
            short_entry=short_entry,
            long_stop=long_stop,
            long_target=long_target,
            short_stop=short_stop,
            short_target=short_target,
            max_bars=int(self.params["max_bars"]),
            cooldown=int(self.params["cooldown"]),
            tradeable=session_mask(
                bars, str(self.params["flat_at"]), str(self.params["session_open"])
            ),
            size=float(self.params["size"]),
            allow_short=bool(self.params["allow_short"]),
        )

