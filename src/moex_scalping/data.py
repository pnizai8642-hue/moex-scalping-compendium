"""Public MOEX ISS candles for the compendium.

Only the free public ISS host is used here. The paid Algopack tables are not
needed for price-based scalping rules; if a research fork adds order-book or
open-interest features, keep the API key in the environment and out of git.
"""

from __future__ import annotations

import ipaddress
import os
import platform
import subprocess
import time
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

BASE = "https://iss.moex.com/iss"
MSK = "Europe/Moscow"
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache" / "iss" / "tqbr"


def _direct_ip() -> str | None:
    override = os.environ.get("FW_DIRECT_IP", "").strip()
    if override:
        return override
    if platform.system() != "Windows":
        return None
    script = (
        "$c = Get-NetIPConfiguration | Where-Object { "
        "$_.IPv4DefaultGateway -and $_.IPv4Address -and "
        "$_.InterfaceAlias -notmatch 'tunnel|xray|outline|tap|vpn|wireguard|happ' "
        "} | Select-Object -First 1; "
        "if ($c) { $c.IPv4Address.IPAddress }"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    candidate = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
    try:
        ipaddress.IPv4Address(candidate)
    except ValueError:
        return None
    return candidate


class _SourceAdapter(HTTPAdapter):
    def __init__(self, source_ip: str) -> None:
        self._source = (source_ip, 0)
        super().__init__()

    def init_poolmanager(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["source_address"] = self._source
        super().init_poolmanager(*args, **kwargs)


def session_for_moex() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "moex-scalping-compendium/0.1"})
    ip = _direct_ip()
    if ip:
        adapter = _SourceAdapter(ip)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
    return session


def _get(session: requests.Session, url: str, params: dict) -> dict:
    last: Exception | None = None
    for attempt in range(3):
        try:
            response = session.get(url, params=params, timeout=60)
        except requests.RequestException as exc:
            last = exc
            time.sleep(2**attempt)
            continue
        if response.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        if not response.ok:
            raise RuntimeError(f"ISS HTTP {response.status_code}: {response.text[:200]}")
        return response.json()
    raise RuntimeError(f"ISS request failed: {type(last).__name__}: {last}")


def fetch_1m(
    ticker: str,
    start: str,
    end: str,
    *,
    engine: str = "stock",
    market: str = "shares",
    board: str = "tqbr",
) -> pd.DataFrame:
    url = (
        f"{BASE}/engines/{engine}/markets/{market}/boards/{board}"
        f"/securities/{ticker.upper()}/candles.json"
    )
    session = session_for_moex()
    rows: list[list] = []
    columns: list[str] = []
    offset = 0
    while True:
        payload = _get(
            session,
            url,
            {"from": start, "till": end, "interval": 1, "start": offset},
        )
        block = payload.get("candles") or {}
        page_columns = [str(c).lower() for c in block.get("columns") or []]
        data = block.get("data") or []
        if not data:
            break
        if not columns:
            columns = page_columns
        rows.extend(data)
        offset += len(data)
        time.sleep(0.05)
    if not rows:
        raise RuntimeError(f"ISS returned no 1m candles for {ticker} {start}..{end}")
    return _normalise(rows, columns)


def _normalise(rows: list[list], columns: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=columns)
    index = pd.to_datetime(frame["begin"]).dt.tz_localize(MSK)
    frame = frame.drop(columns=["begin"])
    frame.index = index
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["open", "high", "low", "close"])
    frame = frame[["open", "high", "low", "close", "volume"]]
    frame.index = frame.index.tz_convert("UTC")
    frame.index.name = "timestamp"
    return frame


def fetch_native(
    ticker: str,
    interval: int,
    start: str,
    end: str,
    *,
    engine: str = "stock",
    market: str = "shares",
    board: str = "tqbr",
) -> pd.DataFrame:
    """A native ISS interval (60 = 1h, 24 = 1d), paginated by ``start``."""
    url = (
        f"{BASE}/engines/{engine}/markets/{market}/boards/{board}"
        f"/securities/{ticker.upper()}/candles.json"
    )
    session = session_for_moex()
    rows: list[list] = []
    columns: list[str] = []
    offset = 0
    while True:
        payload = _get(
            session,
            url,
            {"from": start, "till": end, "interval": interval, "start": offset},
        )
        block = payload.get("candles") or {}
        page_columns = [str(c).lower() for c in block.get("columns") or []]
        data = block.get("data") or []
        if not data:
            break
        if not columns:
            columns = page_columns
        rows.extend(data)
        offset += len(data)
        time.sleep(0.05)
    if not rows:
        raise RuntimeError(
            f"ISS returned no candles for {ticker} interval={interval} {start}..{end}"
        )
    return _normalise(rows, columns)


def resample(frame: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    rule = {"5m": "5min", "15m": "15min", "30m": "30min"}[timeframe]
    local = frame.tz_convert(MSK)
    out = local.resample(rule, label="left", closed="left").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    )
    out = out.dropna(subset=["open", "high", "low", "close"])
    out.index = out.index.tz_convert("UTC")
    out.index.name = "timestamp"
    return out


def cache_path(ticker: str, timeframe: str) -> Path:
    return CACHE / ticker.upper() / f"{timeframe}.parquet"


def _month_chunks(start: str, end: str) -> list[tuple[str, str]]:
    """Split an interval into calendar months.

    A single ISS request for two years of 1m candles can sit for a minute and
    time out; monthly chunks keep every request small and let the caller see
    progress. The chunks overlap by a day, then duplicate timestamps are
    removed.
    """
    first = pd.Timestamp(start).normalize()
    last = pd.Timestamp(end).normalize()
    if first > last:
        raise ValueError("start must not be after end")
    chunks: list[tuple[str, str]] = []
    cursor = first
    while cursor <= last:
        month_end = (cursor + pd.offsets.MonthEnd(0)).normalize()
        chunk_end = min(month_end, last)
        chunks.append((cursor.date().isoformat(), chunk_end.date().isoformat()))
        cursor = chunk_end + pd.Timedelta(days=1)
    return chunks


def fetch_to_cache(
    ticker: str,
    timeframe: str,
    start: str,
    end: str,
    *,
    engine: str = "stock",
    market: str = "shares",
    board: str = "tqbr",
) -> Path:
    if timeframe in {"1h", "1d"}:
        interval = {"1h": 60, "1d": 24}[timeframe]
        bars = fetch_native(
            ticker, interval, start, end, engine=engine, market=market, board=board
        )
    elif timeframe in {"5m", "15m", "30m"}:
        frames = [
            fetch_1m(ticker, chunk_start, chunk_end, engine=engine, market=market, board=board)
            for chunk_start, chunk_end in _month_chunks(start, end)
        ]
        minute = pd.concat(frames)
        minute = minute[~minute.index.duplicated(keep="last")].sort_index()
        bars = resample(minute, timeframe)
    else:
        raise ValueError("supported timeframes: 5m, 15m, 30m, 1h, 1d")
    path = cache_path(ticker, timeframe)
    path.parent.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(path)
    return path


def load_bars(ticker: str, timeframe: str) -> pd.DataFrame:
    path = cache_path(ticker, timeframe)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. Run: python scripts/fetch_data.py --ticker {ticker} "
            f"--timeframe {timeframe} --start 2025-01-01 --end 2026-12-11"
        )
    frame = pd.read_parquet(path)
    frame.index = pd.to_datetime(frame.index, utc=True)
    frame.index.name = "timestamp"
    return frame.sort_index()
