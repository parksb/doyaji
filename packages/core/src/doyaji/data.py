from __future__ import annotations

import csv
import importlib
import io
import os
import sqlite3
import urllib.error
import urllib.request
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
    proxies: Mapping[str, Sequence[str]] | None = None,
    provider: Provider | None = None,
    csv_dir: Path | None = None,
    offline: bool = False,
    refresh: bool = False,
    cache_path: Path | None = None,
) -> PriceFrame:
    """Load aligned daily adjusted close prices with optional proxy chain back-adjusting."""
    if start >= end:
        raise DoyajiError(
            "INVALID_DATE_RANGE",
            f"start ({start}) must be earlier than end ({end}).",
        )

    ordered = _dedupe_tickers(tickers)
    if not ordered:
        raise DoyajiError("EMPTY_TICKERS", "At least one ticker is required.")

    proxy_map = _normalize_proxies(proxies)
    path = cache_path or default_cache_path()
    active_provider = provider or _RouterProvider(csv_dir=csv_dir)
    raw_series: dict[str, dict[date, float]] = {}
    segments_by_ticker: dict[str, list[tuple[str, date, date]]] = {}

    with _connect(path) as conn:
        for ticker in ordered:
            series, segments = _load_series_with_proxies(
                conn,
                ticker,
                proxy_map.get(ticker, ()),
                start,
                end,
                provider=active_provider,
                offline=offline,
                refresh=refresh,
            )
            if not series:
                raise DoyajiError(
                    "NO_PRICE_DATA",
                    f"No price data found for '{ticker}' between {start} and {end}.",
                    hint="Check the ticker symbol, widen the date range, or configure proxies.",
                )
            raw_series[ticker] = series
            segments_by_ticker[ticker] = segments

    return _align_prices(ordered, raw_series, segments_by_ticker)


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


class CsvProvider:
    """Load daily or monthly close prices from local CSV files in a directory."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory.expanduser()

    def has_ticker(self, ticker: str) -> bool:
        return self._resolve_file(ticker) is not None

    def fetch(self, ticker: str, start: date, end: date) -> Mapping[date, float]:
        path = self._resolve_file(ticker)
        if path is None:
            return {}
        return _parse_csv_text(path.read_text(encoding="utf-8"), start, end)

    def _resolve_file(self, ticker: str) -> Path | None:
        if not self._directory.is_dir():
            return None
        safe = ticker.replace(":", "_").upper()
        candidates = {ticker.upper(), safe}
        for path in self._directory.iterdir():
            if path.suffix.lower() == ".csv" and path.stem.upper() in candidates:
                return path
        return None


class FredProvider:
    """Fetch public FRED series CSVs without requiring an API key."""

    def fetch(self, ticker: str, start: date, end: date) -> Mapping[date, float]:
        series_id = ticker.split(":", 1)[1] if ":" in ticker else ticker
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        try:
            with urllib.request.urlopen(url, timeout=15.0) as response:
                text = response.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError) as err:
            raise DoyajiError(
                "FRED_FETCH_FAILED",
                f"Failed to download FRED series '{series_id}': {err}",
                hint="Check network access or provide a local CSV via --csv-dir.",
            ) from err
        return _parse_csv_text(text, start, end)


class FdrProvider:
    """Fetch KRX and global series via optional FinanceDataReader dependency."""

    def fetch(self, ticker: str, start: date, end: date) -> Mapping[date, float]:
        try:
            fdr = importlib.import_module("FinanceDataReader")
        except ImportError as err:
            raise DoyajiError(
                "MISSING_OPTIONAL_DEPENDENCY",
                "finance-datareader is required for KRX: tickers.",
                hint="Install with: uv add 'doyaji-core[krx]'",
            ) from err

        symbol = ticker.split(":", 1)[1] if ticker.startswith("KRX:") else ticker
        frame = fdr.DataReader(symbol, start.isoformat(), end.isoformat())
        if frame.empty:
            return {}

        col = "Adj Close" if "Adj Close" in frame.columns else "Close"
        if col not in frame.columns:
            col = str(frame.columns[0])

        series = frame[col].dropna()
        result: dict[date, float] = {}
        for ts, value in series.items():
            price = float(value)
            if price > 0:
                result[ts.date()] = price
        return result


class _RouterProvider:
    def __init__(self, *, csv_dir: Path | None = None) -> None:
        self._csv = CsvProvider(csv_dir) if csv_dir is not None else None
        self._fred = FredProvider()
        self._fdr = FdrProvider()
        self._yahoo = _YahooProvider()

    def fetch(self, ticker: str, start: date, end: date) -> Mapping[date, float]:
        if self._csv is not None and self._csv.has_ticker(ticker):
            return self._csv.fetch(ticker, start, end)
        if ticker.startswith("FRED:"):
            return self._fred.fetch(ticker, start, end)
        if ticker.startswith("KRX:"):
            return self._fdr.fetch(ticker, start, end)
        return self._yahoo.fetch(ticker, start, end)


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


def _parse_csv_text(text: str, start: date, end: date) -> dict[date, float]:
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return {}

    date_col = _pick_column(reader.fieldnames, ("date", "observation_date"), fallback=0)
    price_col = _pick_column(
        reader.fieldnames,
        ("adj close", "adj_close", "close", "value", "price"),
        fallback=1 if len(reader.fieldnames) > 1 else 0,
    )

    series: dict[date, float] = {}
    for row in reader:
        raw_day = (row.get(date_col) or "").strip()
        raw_val = (row.get(price_col) or "").strip()
        if not raw_day or not raw_val or raw_val == ".":
            continue
        try:
            day = date.fromisoformat(raw_day[:10])
            price = float(raw_val)
        except ValueError:
            continue
        if start <= day <= end and price > 0:
            series[day] = price
    return series


def _pick_column(fieldnames: Sequence[str], preferred: Sequence[str], *, fallback: int) -> str:
    lower_map = {name.strip().lower(): name for name in fieldnames}
    for candidate in preferred:
        if candidate in lower_map:
            return lower_map[candidate]
    return fieldnames[fallback]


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

    fetched_counts: list[tuple[date, date, int]] = []
    for gap_start, gap_end in missing:
        fetched = provider.fetch(ticker, gap_start, gap_end)
        _upsert_prices(conn, ticker, fetched)
        fetched_counts.append((gap_start, gap_end, len(fetched)))

    total_fetched = sum(count for _, _, count in fetched_counts)
    if row is None and total_fetched == 0:
        return

    new_start = start if row is None or refresh else min(start, date.fromisoformat(row[0]))
    if row is None or refresh:
        new_end = end
    else:
        prev_end = date.fromisoformat(row[1])
        forward_failed = any(
            g_start > prev_end and (g_end - g_start).days > 7 and count == 0
            for g_start, g_end, count in fetched_counts
        )
        new_end = prev_end if forward_failed else max(end, prev_end)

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


def _normalize_proxies(
    proxies: Mapping[str, Sequence[str]] | None,
) -> dict[str, tuple[str, ...]]:
    if not proxies:
        return {}

    normalized: dict[str, tuple[str, ...]] = {}
    for raw_target, raw_chain in proxies.items():
        target = raw_target.strip().upper()
        chain = _dedupe_tickers(raw_chain)
        if target in chain:
            raise DoyajiError(
                "INVALID_PROXY",
                f"Proxy chain for '{target}' cannot reference itself.",
            )
        if target and chain:
            normalized[target] = chain
    return normalized


def _load_series_with_proxies(
    conn: sqlite3.Connection,
    ticker: str,
    proxy_chain: tuple[str, ...],
    start: date,
    end: date,
    *,
    provider: Provider,
    offline: bool,
    refresh: bool,
) -> tuple[dict[date, float], list[tuple[str, date, date]]]:
    _ensure_cached(conn, ticker, start, end, provider=provider, offline=offline, refresh=refresh)
    stitched = _read_prices(conn, ticker, start, end)
    segments: list[tuple[str, date, date]] = (
        [(ticker, min(stitched), max(stitched))] if stitched else []
    )

    for proxy in proxy_chain:
        if stitched and min(stitched) <= start:
            break

        fetch_end = min(stitched) if stitched else end
        _ensure_cached(
            conn,
            proxy,
            start,
            fetch_end,
            provider=provider,
            offline=offline,
            refresh=refresh,
        )
        proxy_series = _read_prices(conn, proxy, start, fetch_end)
        if not proxy_series:
            continue

        if not stitched:
            stitched = dict(proxy_series)
            segments = [(proxy, min(stitched), max(stitched))]
            continue

        earliest = min(stitched)
        earlier_dates = [d for d in proxy_series if d < earliest]
        if not earlier_dates:
            continue

        anchor = _find_anchor_date(proxy_series, earliest)
        if anchor is None:
            continue

        ratio = stitched[earliest] / proxy_series[anchor]
        for day in earlier_dates:
            stitched[day] = proxy_series[day] * ratio
        segments.insert(0, (proxy, min(earlier_dates), max(earlier_dates)))

    return stitched, segments


def _find_anchor_date(series: Mapping[date, float], target: date) -> date | None:
    if target in series:
        return target

    before = [d for d in series if d < target]
    if before:
        return max(before)
    return None


def _align_prices(
    tickers: tuple[str, ...],
    raw_series: Mapping[str, Mapping[date, float]],
    segments_by_ticker: Mapping[str, Sequence[tuple[str, date, date]]],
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
    win_start, win_end = all_dates[0], all_dates[-1]

    for col, ticker in enumerate(tickers):
        series = raw_series[ticker]
        last_price = _last_price_on_or_before(series, win_start)
        for row, day in enumerate(all_dates):
            if day in series:
                last_price = series[day]
            matrix[row, col] = last_price
        provenance[ticker] = _clip_provenance(
            segments_by_ticker.get(ticker, ()),
            win_start,
            win_end,
        )

    return PriceFrame(
        dates=tuple(all_dates),
        tickers=tickers,
        prices=matrix,
        provenance=provenance,
    )


def _clip_provenance(
    segments: Sequence[tuple[str, date, date]],
    win_start: date,
    win_end: date,
) -> tuple[str, ...]:
    clipped: list[str] = []
    for source, seg_start, seg_end in segments:
        lo = max(seg_start, win_start)
        hi = min(seg_end, win_end)
        if lo <= hi:
            clipped.append(f"{source}:{lo.isoformat()}..{hi.isoformat()}")
    return tuple(clipped)


def _last_price_on_or_before(series: Mapping[date, float], target: date) -> float:
    eligible = [d for d in series if d <= target]
    if not eligible:
        raise DoyajiError(
            "NO_OVERLAPPING_DATES",
            f"Missing initial price on or before {target}.",
        )
    return series[max(eligible)]
