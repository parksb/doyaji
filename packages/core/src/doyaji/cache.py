from __future__ import annotations

import os
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path

import msgspec

from doyaji.models import DoyajiError
from doyaji.providers import Provider


class CacheEntry(msgspec.Struct, frozen=True):
    ticker: str
    first_date: date
    last_date: date
    rows: int
    covered_start: date
    covered_end: date


def default_cache_path() -> Path:
    """Resolve the SQLite cache file path respecting XDG and DOYAJI_CACHE_DIR."""
    override = os.environ.get("DOYAJI_CACHE_DIR")
    if override:
        return Path(override) / "prices.db"

    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "doyaji" / "prices.db"


def cache_status(cache_path: Path | None = None) -> list[CacheEntry]:
    """Return cached ticker summaries from the local SQLite store."""
    path = cache_path or default_cache_path()
    if not path.exists():
        return []

    with connect(path) as conn:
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

    with connect(path) as conn:
        if tickers is None:
            deleted = conn.execute("DELETE FROM prices").rowcount
            conn.execute("DELETE FROM coverage")
            return deleted

        deleted = 0
        for raw in tickers:
            ticker = raw.strip().upper()
            if not ticker:
                continue
            deleted += conn.execute("DELETE FROM prices WHERE ticker = ?", (ticker,)).rowcount
            conn.execute("DELETE FROM coverage WHERE ticker = ?", (ticker,))
        return deleted


def connect(path: Path) -> sqlite3.Connection:
    """Open or initialize the WAL-enabled SQLite price cache."""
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


def ensure_cached(
    conn: sqlite3.Connection,
    ticker: str,
    start: date,
    end: date,
    *,
    provider: Provider,
    offline: bool,
    refresh: bool,
) -> None:
    """Fetch only missing date ranges for ticker and update coverage atomically."""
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

    fetched_counts: list[tuple[date, date, int]] = []
    for gap_start, gap_end in missing:
        fetched = provider.fetch(ticker, gap_start, gap_end)
        _upsert_prices(conn, ticker, fetched)
        fetched_counts.append((gap_start, gap_end, len(fetched)))

    total_fetched = sum(count for _, _, count in fetched_counts)
    if row is None and total_fetched == 0:
        return

    new_start, new_end = _updated_coverage(row, start, end, fetched_counts, refresh=refresh)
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


def read_prices(
    conn: sqlite3.Connection,
    ticker: str,
    start: date,
    end: date,
) -> dict[date, float]:
    """Read cached close prices for ticker within [start, end]."""
    rows = conn.execute(
        """
        SELECT day, close FROM prices
        WHERE ticker = ? AND day >= ? AND day <= ?
        ORDER BY day
        """,
        (ticker, start.isoformat(), end.isoformat()),
    ).fetchall()
    return {date.fromisoformat(day): float(close) for day, close in rows}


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


def _updated_coverage(
    row: tuple[str, str] | None,
    start: date,
    end: date,
    fetched_counts: Sequence[tuple[date, date, int]],
    *,
    refresh: bool,
) -> tuple[date, date]:
    if row is None or refresh:
        return start, end

    prev_start = date.fromisoformat(row[0])
    prev_end = date.fromisoformat(row[1])
    forward_failed = any(
        g_start > prev_end and (g_end - g_start).days > 7 and count == 0
        for g_start, g_end, count in fetched_counts
    )
    return min(start, prev_start), (prev_end if forward_failed else max(end, prev_end))


def _upsert_prices(
    conn: sqlite3.Connection,
    ticker: str,
    series: Mapping[date, float],
) -> None:
    if not series:
        return

    allow_zero = ticker.startswith("FRED:")
    rows = [
        (ticker, day.isoformat(), float(price))
        for day, price in series.items()
        if (price >= 0.0 if allow_zero else price > 0.0)
    ]
    conn.executemany(
        """
        INSERT INTO prices (ticker, day, close)
        VALUES (?, ?, ?)
        ON CONFLICT(ticker, day) DO UPDATE SET close = excluded.close
        """,
        rows,
    )
