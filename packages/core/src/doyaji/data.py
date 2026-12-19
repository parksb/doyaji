from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np

from doyaji.cache import (
    CacheEntry,
    cache_status,
    clear_cache,
    connect,
    default_cache_path,
    ensure_cached,
    read_prices,
)
from doyaji.models import DoyajiError, PriceFrame
from doyaji.providers import (
    CsvProvider,
    FdrProvider,
    FredProvider,
    Provider,
    RouterProvider,
)

__all__ = [
    "CacheEntry",
    "CsvProvider",
    "FdrProvider",
    "FredProvider",
    "Provider",
    "cache_status",
    "clear_cache",
    "default_cache_path",
    "load",
]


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
    active_provider = provider or RouterProvider(csv_dir=csv_dir)
    raw_series: dict[str, dict[date, float]] = {}
    segments_by_ticker: dict[str, list[tuple[str, date, date]]] = {}

    with connect(path) as conn:
        for ticker in ordered:
            series, segments = _load_with_proxies(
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


def _dedupe_tickers(tickers: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in tickers:
        ticker = raw.strip().upper()
        if ticker and ticker not in seen:
            seen.add(ticker)
            ordered.append(ticker)
    return tuple(ordered)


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


def _load_with_proxies(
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
    ensure_cached(conn, ticker, start, end, provider=provider, offline=offline, refresh=refresh)
    stitched = read_prices(conn, ticker, start, end)
    segments: list[tuple[str, date, date]] = (
        [(ticker, min(stitched), max(stitched))] if stitched else []
    )

    for proxy in proxy_chain:
        if stitched and min(stitched) <= start:
            break

        fetch_end = min(stitched) if stitched else end
        ensure_cached(
            conn,
            proxy,
            start,
            fetch_end,
            provider=provider,
            offline=offline,
            refresh=refresh,
        )
        proxy_series = read_prices(conn, proxy, start, fetch_end)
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
    return max(before) if before else None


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
