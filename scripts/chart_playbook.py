"""Render the 1h chart playbook for the high-volatility MOEX core.

The script reads cached ISS bars, computes the same Bollinger/ATR/EMA levels
as the compendium, and writes one annotated PNG per asset plus a levels JSON.
It is intentionally separate from the backtest runner: this is a discretionary
chart map, not a new signal.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from exchange.strategies.base import atr, ema, rsi
from matplotlib.patches import Rectangle

from moex_scalping.strategies import bandwidth_percentile, bollinger

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "charts"
MSK = "Europe/Moscow"

# Directional bias is the daily trend from the compendium screen. A squeeze
# breakout is taken with the trend; the opposite band is only a warning line.
ASSETS = {
    "SMLT": "short",
    "VKCO": "long",
    "OZON": "short",
    "GAZP": "short",
    "PLZL": "short",
}


def _main_session(frame: pd.DataFrame) -> pd.DataFrame:
    local = frame.index.tz_convert(MSK)
    keep = (local.hour >= 9) & (local.hour < 19)
    return frame.loc[keep]


def _load(data_dir: Path, ticker: str, timeframe: str) -> pd.DataFrame:
    path = data_dir / ticker / f"{timeframe}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing")
    frame = pd.read_parquet(path)
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame.sort_index()


def _levels(frame: pd.DataFrame, daily: pd.DataFrame, side: str) -> dict:
    close = frame["close"]
    middle, upper, lower = bollinger(close, 20, 2.0)
    bw = bandwidth_percentile(close, 20, 2.0, 120)
    atr_h = atr(frame, 14)
    daily_atr = atr(daily, 14)
    last = float(close.iloc[-1])
    trigger = float(lower.iloc[-1] if side == "short" else upper.iloc[-1])
    mid = float(middle.iloc[-1])
    opposite = float(upper.iloc[-1] if side == "short" else lower.iloc[-1])
    atr_day = float(daily_atr.iloc[-1])
    if side == "short":
        stop = max(mid, trigger + 0.3 * atr_day)
        t1 = trigger - 1.5 * (stop - trigger)
        t2 = trigger - 2.0 * (stop - trigger)
    else:
        stop = min(mid, trigger - 0.3 * atr_day)
        t1 = trigger + 1.5 * (trigger - stop)
        t2 = trigger + 2.0 * (trigger - stop)
    return {
        "ticker": "",
        "last": round(last, 3),
        "side": side,
        "trigger": round(trigger, 3),
        "opposite": round(opposite, 3),
        "mid": round(mid, 3),
        "stop": round(stop, 3),
        "t1": round(t1, 3),
        "t2": round(t2, 3),
        "risk": round(abs(stop - trigger), 3),
        "risk_pct": round(abs(stop - trigger) / trigger * 100, 2),
        "bw_pct": round(float(bw.iloc[-1]), 3),
        "rsi": round(float(rsi(close, 14).iloc[-1]), 1),
        "ema50": round(float(ema(close, 50).iloc[-1]), 3),
        "ema200": round(float(ema(close, 200).iloc[-1]), 3),
        "atr_h": round(float(atr_h.iloc[-1]), 3),
        "atr_day": round(atr_day, 3),
        "atr_day_pct": round(atr_day / last * 100, 2),
        "hi20": round(float(frame["high"].tail(20).max()), 3),
        "lo20": round(float(frame["low"].tail(20).min()), 3),
        "last_bar": str(frame.index[-1]),
    }


def _chart(frame: pd.DataFrame, info: dict, path: Path) -> None:
    tail = frame.tail(160).copy()
    close = tail["close"]
    middle, upper, lower = bollinger(close, 20, 2.0)
    e50 = ema(close, 50)
    e200 = ema(close, 200)
    x = np.arange(len(tail))
    width = 0.62

    fig, (ax, axv) = plt.subplots(
        2, 1, figsize=(14, 8.2), sharex=True, gridspec_kw={"height_ratios": [4, 1]}
    )
    fig.subplots_adjust(left=0.07, right=0.82, top=0.92, bottom=0.08, hspace=0.05)

    ax.fill_between(x, lower, upper, color="#4c78a8", alpha=0.10, label="Bollinger 20/2")
    ax.plot(x, upper, color="#4c78a8", lw=0.9, alpha=0.8)
    ax.plot(x, lower, color="#4c78a8", lw=0.9, alpha=0.8)
    ax.plot(x, middle, color="#4c78a8", lw=1.0, ls="--", alpha=0.8, label="BB middle")
    ax.plot(x, e50, color="#f58518", lw=1.1, label="EMA 50")
    ax.plot(x, e200, color="#54a24b", lw=1.1, label="EMA 200")

    for i, (_, row) in enumerate(tail.iterrows()):
        up = row["close"] >= row["open"]
        color = "#2e9e5b" if up else "#d64545"
        ax.vlines(i, row["low"], row["high"], color=color, lw=0.7)
        body_low = min(row["open"], row["close"])
        body_h = max(abs(row["close"] - row["open"]), 0.01 * info["last"])
        ax.add_patch(
            Rectangle((i - width / 2, body_low), width, body_h, facecolor=color, edgecolor=color)
        )
        axv.bar(i, row["volume"], color=color, width=0.8, alpha=0.7)

    levels = [
        ("trigger", info["trigger"], "#1f6feb", "--"),
        ("stop", info["stop"], "#d64545", "-"),
        ("T1", info["t1"], "#2e9e5b", ":"),
        ("T2", info["t2"], "#2e9e5b", "--"),
        ("mid", info["mid"], "#888888", ":"),
        ("opposite", info["opposite"], "#bbbbbb", ":"),
    ]
    for name, value, color, style in levels:
        ax.axhline(value, color=color, lw=1.2, ls=style, alpha=0.9)
        ax.text(
            len(tail) + 0.5,
            value,
            f" {name} {value:,.2f}",
            color=color,
            va="center",
            fontsize=8.5,
            clip_on=False,
        )

    ax.set_xlim(-1, len(tail))
    ax.grid(True, alpha=0.15)
    ax.legend(loc="upper left", fontsize=8, ncol=4, frameon=False)
    ax.set_ylabel("цена, ₽")
    side_ru = "шорт" if info["side"] == "short" else "лонг"
    trend_ru = "вверх" if info["ema50"] > info["ema200"] else "вниз"
    ax.set_title(
        f"{info['ticker']} · 1h · последняя {info['last']:,.2f} ₽ · "
        f"BW pct {info['bw_pct']:.2f} · дневной тренд {trend_ru} · сценарий {side_ru}",
        loc="left",
        fontsize=12,
        fontweight="bold",
    )
    axv.set_ylabel("объём")
    axv.grid(True, alpha=0.15)
    step = max(1, len(tail) // 8)
    ticks = list(range(0, len(tail), step))
    labels = [tail.index[i].tz_convert(MSK).strftime("%d.%m\n%H:%M") for i in ticks]
    axv.set_xticks(ticks)
    axv.set_xticklabels(labels, fontsize=8)
    fig.text(
        0.07,
        0.015,
        "Триггер — закрытие 1h за полосой; стоп — середина полосы или 0.3 дневного ATR "
        "(что шире); T1/T2 — 1.5R/2R. Не торговый сигнал.",
        fontsize=8,
        color="#555555",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "cache" / "iss" / "tqbr"))
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    levels = {}
    for ticker, side in ASSETS.items():
        hourly = _main_session(_load(data_dir, ticker, "1h"))
        hourly = hourly[hourly.index >= hourly.index.max() - pd.Timedelta(days=40)]
        daily = _load(data_dir, ticker, "1d")
        info = _levels(hourly, daily, side)
        info["ticker"] = ticker
        levels[ticker] = info
        _chart(hourly, info, OUT / f"{ticker}_1h.png")
        print(ticker, info)
    (OUT / "levels.json").write_text(json.dumps(levels, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
