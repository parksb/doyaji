from __future__ import annotations

import os
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Protocol

import msgspec
import numpy as np

from doyaji.models import DoyajiError, PriceFrame


class Provider(Protocol):
    """Market data source returning adjusted daily close prices keyed by date."""

    def fetch(self, ticker: str, start: date, end: date) -> Mapping[date, float]: ...


class CacheEntry(msgspec.Struct, frozen=True):
    ticker: str
    first_date: date
    last_date: date
    rows: int
    covered_start: date
    covered_end: date


def load(
    tickers: Sequence[str],
    start: date,
    end: date,
    *,
    provider: Provider | None = None,
    offline: bool = False,
    refresh: bool = False,
    cache_path: Path | None = None,
) -> PriceFrame:
    """Load aligned daily adjusted close prices using the local SQLite WAL cache."""
    if start >= end:
        raise DoyajiError(
            "INVALID_DATE_RANGE",
            f"start ({start}) must be earlier than end ({end}).",
        )

    ordered = _dedupe_tickers(tickers)
    if not ordered:
        raise DoyajiError("EMPTY_TICKERS", "At least one ticker is required.")

    path = cache_path or default_cache_path()
    active_provider = provider or _YahooProvider()
    raw_series: dict[str, dict[date, float]] = {}

    with _connect(path) as conn:
        for ticker in ordered:
            _ensure_cached(
                conn,
                ticker,
                start,
                end,
                provider=active_provider,
                offline=offline,
                refresh=refresh,
            )
            series = _read_prices(conn, ticker, start, end)
            if not series:
                raise DoyajiError(
                    "NO_PRICE_DATA",
                    f"No price data found for '{ticker}' between {start} and {end}.",
                    hint="Check the ticker symbol or widen the date range.",
                )
            raw_series[ticker] = series

    return _align_prices(ordered, raw_series)


def cache_status(cache_path: Path | None = None) -> list[CacheEntry]:
    """Return cached ticker summaries from the local SQLite store."""
    path = cache_path or default_cache_path()
    if not path.exists():
        return []

    with _connect(path) as conn:
        rows = conn.execute(
            """
            SELECT p.ticker, MIN(p.day), MAX(p.day), COUNT(*),
                   c.covered_start, c.covered_end
            FROM prices p
            JOIN coverage c ON p.ticker = c.ticker
            GROUP BY p.ticker
            ORDER BY p.ticker
            """
        ).fetchall()

    return [
        CacheEntry(
            ticker=row[0],
            first_date=date.fromisoformat(row[1]),
            last_date=date.fromisoformat(row[2]),
            rows=int(row[3]),
            covered_start=date.fromisoformat(row[4]),
            covered_end=date.fromisoformat(row[5]),
        )
        for row in rows
    ]


def clear_cache(
    tickers: Sequence[str] | None = None,
    *,
    cache_path: Path | None = None,
) -> int:
    """Remove cached price rows for specified tickers or the entire cache."""
    path = cache_path or default_cache_path()
    if not path.exists():
        return 0

    with _connect(path) as conn:
        if tickers is None:
            deleted = conn.execute("DELETE FROM prices").rowcount
            conn.execute("DELETE FROM coverage")
            return deleted

        cleaned = _dedupe_tickers(tickers)
        deleted = 0
        for ticker in cleaned:
            deleted += conn.execute("DELETE FROM prices WHERE ticker = ?", (ticker,)).rowcount
            conn.execute("DELETE FROM coverage WHERE ticker = ?", (ticker,))
        return deleted


def default_cache_path() -> Path:
    """Resolve the SQLite cache file path respecting XDG and DOYAJI_CACHE_DIR."""
    override = os.environ.get("DOYAJI_CACHE_DIR")
    if override:
        return Path(override) / "prices.db"

    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "doyaji" / "prices.db"


class _YahooProvider:
    def fetch(self, ticker: str, start: date, end: date) -> Mapping[date, float]:
        import yfinance as yf

        exclusive_end = end + timedelta(days=1)
        frame = yf.Ticker(ticker).history(
            start=start.isoformat(),
            end=exclusive_end.isoformat(),
            auto_adjust=True,
        )
        if frame.empty or "Close" not in frame.columns:
            return {}

        closes = frame["Close"].dropna()
        result: dict[date, float] = {}
        for ts, value in closes.items():
            price = float(value)
            if price > 0:
                result[ts.date()] = price
        return result


def _dedupe_tickers(tickers: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in tickers:
        ticker = raw.strip().upper()
        if ticker and ticker not in seen:
            seen.add(ticker)
            ordered.append(ticker)
    return tuple(ordered)


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prices (
            ticker TEXT NOT NULL,
            day TEXT NOT NULL,
            close REAL NOT NULL,
            PRIMARY KEY (ticker, day)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS coverage (
            ticker TEXT PRIMARY KEY,
            covered_start TEXT NOT NULL,
            covered_end TEXT NOT NULL
        )
        """
    )
    return conn


def _ensure_cached(
    conn: sqlite3.Connection,
    ticker: str,
    start: date,
    end: date,
    *,
    provider: Provider,
    offline: bool,
    refresh: bool,
) -> None:
    row = conn.execute(
        "SELECT covered_start, covered_end FROM coverage WHERE ticker = ?",
        (ticker,),
    ).fetchone()

    missing = _missing_ranges(row, start, end, refresh=refresh)
    if not missing:
        return

    if offline:
        raise DoyajiError(
            "CACHE_MISS",
            f"Cached data for '{ticker}' does not cover {start}..{end} in offline mode.",
            hint="Run without --offline or update cache with `doyaji cache update`.",
        )

    for gap_start, gap_end in missing:
        fetched = provider.fetch(ticker, gap_start, gap_end)
        _upsert_prices(conn, ticker, fetched)

    new_start = start if row is None or refresh else min(start, date.fromisoformat(row[0]))
    new_end = end if row is None or refresh else max(end, date.fromisoformat(row[1]))
    conn.execute(
        """
        INSERT INTO coverage (ticker, covered_start, covered_end)
        VALUES (?, ?, ?)
        ON CONFLICT(ticker) DO UPDATE SET
            covered_start = excluded.covered_start,
            covered_end = excluded.covered_end
        """,
        (ticker, new_start.isoformat(), new_end.isoformat()),
    )
    conn.commit()


def _missing_ranges(
    coverage_row: tuple[str, str] | None,
    start: date,
    end: date,
    *,
    refresh: bool,
) -> list[tuple[date, date]]:
    if coverage_row is None or refresh:
        return [(start, end)]

    cov_start = date.fromisoformat(coverage_row[0])
    cov_end = date.fromisoformat(coverage_row[1])
    gaps: list[tuple[date, date]] = []

    if start < cov_start:
        gaps.append((start, cov_start - timedelta(days=1)))
    if end > cov_end:
        gaps.append((cov_end + timedelta(days=1), end))
    return gaps


def _upsert_prices(
    conn: sqlite3.Connection,
    ticker: str,
    series: Mapping[date, float],
) -> None:
    if not series:
        return

    rows = [(ticker, day.isoformat(), float(price)) for day, price in series.items() if price > 0]
    conn.executemany(
        """
        INSERT INTO prices (ticker, day, close)
        VALUES (?, ?, ?)
        ON CONFLICT(ticker, day) DO UPDATE SET close = excluded.close
        """,
        rows,
    )


def _read_prices(
    conn: sqlite3.Connection,
    ticker: str,
    start: date,
    end: date,
) -> dict[date, float]:
    rows = conn.execute(
        """
        SELECT day, close FROM prices
        WHERE ticker = ? AND day >= ? AND day <= ?
        ORDER BY day
        """,
        (ticker, start.isoformat(), end.isoformat()),
    ).fetchall()
    return {date.fromisoformat(day): float(close) for day, close in rows}


def _align_prices(
    tickers: tuple[str, ...],
    raw_series: Mapping[str, Mapping[date, float]],
) -> PriceFrame:
    common_start = max(min(series.keys()) for series in raw_series.values())
    all_dates = sorted({d for series in raw_series.values() for d in series if d >= common_start})

    if not all_dates:
        raise DoyajiError(
            "NO_OVERLAPPING_DATES",
            "Tickers have no overlapping trading dates in the requested period.",
            hint="Use a later --start date or configure proxy tickers.",
        )

    matrix = np.empty((len(all_dates), len(tickers)), dtype=np.float64)
    provenance: dict[str, tuple[str, ...]] = {}

    for col, ticker in enumerate(tickers):
        series = raw_series[ticker]
        last_price = _last_price_on_or_before(series, all_dates[0])
        for row, day in enumerate(all_dates):
            if day in series:
                last_price = series[day]
            matrix[row, col] = last_price
        provenance[ticker] = (f"{ticker}:{all_dates[0].isoformat()}..{all_dates[-1].isoformat()}",)

    return PriceFrame(
        dates=tuple(all_dates),
        tickers=tickers,
        prices=matrix,
        provenance=provenance,
    )


def _last_price_on_or_before(series: Mapping[date, float], target: date) -> float:
    eligible = [d for d in series if d <= target]
    if not eligible:
        raise DoyajiError(
            "NO_OVERLAPPING_DATES",
            f"Missing initial price on or before {target}.",
        )
    return series[max(eligible)]
