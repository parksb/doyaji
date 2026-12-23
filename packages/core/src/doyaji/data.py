from __future__ import annotations

import sqlite3
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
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
from doyaji.metrics import infer_bar_frequency
from doyaji.models import Calendar, DoyajiError, PriceFrame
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
    "infer_currency",
    "infer_default_currency",
    "infer_market_region",
    "load",
]

_AUX_LOOKBACK_DAYS = 45
_DAILY_GAP_BARS = 10
_PERIODIC_GAP_BARS = 3

_DEFAULT_FX_PROXIES: dict[str, tuple[str, ...]] = {
    "KRW=X": ("FRED:DEXKOUS",),
    "JPY=X": ("FRED:DEXJPUS",),
    "CAD=X": ("FRED:DEXCAUS",),
    "CNY=X": ("FRED:DEXCHUS",),
    "HKD=X": ("FRED:DEXHKUS",),
    "TWD=X": ("FRED:DEXTAUS",),
}

_SUFFIX_CURRENCIES: dict[str, str] = {
    ".KS": "KRW",
    ".KQ": "KRW",
    ".T": "JPY",
    ".HK": "HKD",
    ".SS": "CNY",
    ".SZ": "CNY",
    ".TW": "TWD",
    ".TWO": "TWD",
    ".AX": "AUD",
    ".TO": "CAD",
    ".DE": "EUR",
    ".PA": "EUR",
    ".AS": "EUR",
    ".MI": "EUR",
    ".MC": "EUR",
    ".BR": "EUR",
    ".VI": "EUR",
    ".SW": "CHF",
}

_INDEX_CURRENCIES: dict[str, str] = {
    "^KS11": "KRW",
    "^KS200": "KRW",
    "^KQ11": "KRW",
    "^N225": "JPY",
    "^TOPX": "JPY",
    "^HSI": "HKD",
    "^TWII": "TWD",
    "^AXJO": "AUD",
    "^GSPTSE": "CAD",
    "^GDAXI": "EUR",
    "^FCHI": "EUR",
    "^STOXX50E": "EUR",
    "^FTSE": "GBP",
}

_APAC_SUFFIXES = (".KS", ".KQ", ".T", ".HK", ".SS", ".SZ", ".TW", ".TWO", ".AX")
_APAC_INDICES = frozenset({"^KS11", "^KS200", "^KQ11", "^N225", "^TOPX", "^HSI", "^TWII", "^AXJO"})
_EU_SUFFIXES = (".L", ".DE", ".PA", ".AS", ".MI", ".MC", ".BR", ".VI", ".SW")
_EU_INDICES = frozenset({"^GDAXI", "^FCHI", "^FTSE", "^STOXX50E"})


def infer_currency(
    ticker: str,
    asset_currencies: Mapping[str, str] | None = None,
) -> str:
    """Infer the trading currency of a ticker with optional explicit overrides."""
    symbol = ticker.strip().upper()
    if asset_currencies and symbol in asset_currencies:
        return asset_currencies[symbol].strip().upper()
    if symbol.startswith("KRX:"):
        return "KRW"
    if symbol in _INDEX_CURRENCIES:
        return _INDEX_CURRENCIES[symbol]
    for suffix, code in _SUFFIX_CURRENCIES.items():
        if symbol.endswith(suffix):
            return code
    return "USD"


def infer_default_currency(
    tickers: Sequence[str],
    asset_currencies: Mapping[str, str] | None = None,
) -> str:
    """Infer a reporting currency when all tickers share one currency, else USD."""
    found = {infer_currency(t, asset_currencies) for t in tickers if t.strip()}
    return next(iter(found)) if len(found) == 1 else "USD"


def infer_market_region(ticker: str) -> str:
    """Classify a ticker into a broad market timezone region (AMERICAS, APAC, EU)."""
    symbol = ticker.strip().upper()
    if symbol.startswith("KRX:") or symbol in _APAC_INDICES or symbol.endswith(_APAC_SUFFIXES):
        return "APAC"
    if symbol in _EU_INDICES or symbol.endswith(_EU_SUFFIXES):
        return "EU"
    return "AMERICAS"


def load(
    tickers: Sequence[str],
    start: date,
    end: date,
    *,
    aux_tickers: Sequence[str] = (),
    proxies: Mapping[str, Sequence[str]] | None = None,
    currency: str | None = None,
    asset_currencies: Mapping[str, str] | None = None,
    fx_ticker: str | None = None,
    calendar: Calendar | str = Calendar.UNION,
    benchmark: str | None = None,
    provider: Provider | None = None,
    csv_dir: Path | None = None,
    offline: bool = False,
    refresh: bool = False,
    cache_path: Path | None = None,
) -> PriceFrame:
    """Load aligned adjusted close prices with currency normalization, proxies, and gap checks."""
    if start >= end:
        raise DoyajiError(
            "INVALID_DATE_RANGE",
            f"start ({start}) must be earlier than end ({end}).",
        )

    primary = _dedupe_tickers(tickers)
    if not primary:
        raise DoyajiError("EMPTY_TICKERS", "At least one ticker is required.")

    primary_set = set(primary)
    aux = tuple(t for t in _dedupe_tickers(aux_tickers) if t not in primary_set)
    cal = _resolve_calendar(calendar, benchmark)
    proxy_map = _normalize_proxies(proxies)
    ccy_overrides = _normalize_currencies(asset_currencies)
    target_ccy = currency.strip().upper() if currency else None
    path = cache_path or default_cache_path()
    active_provider = provider or RouterProvider(csv_dir=csv_dir)

    primary_raw: dict[str, dict[date, float]] = {}
    aux_raw: dict[str, dict[date, float]] = {}
    segments_by_ticker: dict[str, list[tuple[str, date, date]]] = {}

    with _LazyCache(path) as cache:
        fx_rates, fx_segments = _load_required_fx(
            cache,
            primary,
            proxy_map,
            start,
            end,
            target_currency=target_ccy,
            asset_currencies=ccy_overrides,
            fx_ticker=fx_ticker,
            provider=active_provider,
            offline=offline,
            refresh=refresh,
        )

        for ticker in primary:
            series, segments = _load_with_proxies(
                cache,
                ticker,
                proxy_map.get(ticker, ()),
                start,
                end,
                target_start=start,
                target_currency=target_ccy,
                asset_currencies=ccy_overrides,
                fx_rates=fx_rates,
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
            primary_raw[ticker] = series
            segments_by_ticker[ticker] = segments

        for ticker in aux:
            series, segments = _load_aux_series(
                cache,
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
            aux_raw[ticker] = series
            segments_by_ticker[ticker] = segments

    for fx_sym, segs in fx_segments.items():
        segments_by_ticker.setdefault(fx_sym, segs)

    return _align_prices(
        primary,
        aux,
        primary_raw,
        aux_raw,
        segments_by_ticker,
        calendar=cal,
        benchmark=benchmark.strip().upper() if benchmark else None,
        currency=target_ccy,
    )


class _LazyCache:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._conn: sqlite3.Connection | None = None

    def connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = connect(self._path)
        return self._conn

    def __enter__(self) -> _LazyCache:
        return self

    def __exit__(self, *_: object) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def _is_local_source(provider: Provider, ticker: str) -> bool:
    if isinstance(provider, CsvProvider):
        return True
    return isinstance(provider, RouterProvider) and provider.is_local(ticker)


def _fetch_series(
    cache: _LazyCache,
    ticker: str,
    start: date,
    end: date,
    *,
    provider: Provider,
    offline: bool,
    refresh: bool,
) -> dict[date, float]:
    if _is_local_source(provider, ticker):
        return dict(provider.fetch(ticker, start, end))
    conn = cache.connection()
    ensure_cached(conn, ticker, start, end, provider=provider, offline=offline, refresh=refresh)
    return read_prices(conn, ticker, start, end)


def _load_required_fx(
    cache: _LazyCache,
    primary: tuple[str, ...],
    proxy_map: Mapping[str, tuple[str, ...]],
    start: date,
    end: date,
    *,
    target_currency: str | None,
    asset_currencies: Mapping[str, str],
    fx_ticker: str | None,
    provider: Provider,
    offline: bool,
    refresh: bool,
) -> tuple[dict[str, dict[date, float]], dict[str, list[tuple[str, date, date]]]]:
    if target_currency is None:
        return {}, {}

    needed_ccys: set[str] = set()
    for ticker in primary:
        chain = (ticker, *proxy_map.get(ticker, ()))
        for sym in chain:
            src_ccy = infer_currency(sym, asset_currencies)
            if src_ccy != target_currency:
                if src_ccy != "USD":
                    needed_ccys.add(src_ccy)
                if target_currency != "USD":
                    needed_ccys.add(target_currency)

    if not needed_ccys:
        return {}, {}

    fx_rates: dict[str, dict[date, float]] = {}
    fx_segments: dict[str, list[tuple[str, date, date]]] = {}
    override_sym = fx_ticker.strip().upper() if fx_ticker else None

    for ccy in sorted(needed_ccys):
        use_override = override_sym is not None and (
            ccy == target_currency or len(needed_ccys) == 1
        )
        fx_sym = override_sym if use_override and override_sym is not None else f"{ccy}=X"
        explicit_chain = proxy_map.get(fx_sym)
        if explicit_chain:
            fx_chain = explicit_chain
            optional_proxy = False
        else:
            fx_chain = _DEFAULT_FX_PROXIES.get(fx_sym, ())
            optional_proxy = True

        series, segs = _load_aux_series(
            cache,
            fx_sym,
            fx_chain,
            start,
            end,
            provider=provider,
            offline=offline,
            refresh=refresh,
            optional_proxy=optional_proxy,
        )
        if not series:
            raise DoyajiError(
                "NO_PRICE_DATA",
                f"No FX rate data found for '{fx_sym}' between {start} and {end}.",
                hint="Pass --fx-ticker or provide a local FX CSV via --csv-dir.",
            )
        fx_rates[ccy] = series
        fx_segments[fx_sym] = segs

    return fx_rates, fx_segments


def _load_aux_series(
    cache: _LazyCache,
    ticker: str,
    proxy_chain: tuple[str, ...],
    start: date,
    end: date,
    *,
    provider: Provider,
    offline: bool,
    refresh: bool,
    optional_proxy: bool = False,
) -> tuple[dict[date, float], list[tuple[str, date, date]]]:
    lookback_start = start - timedelta(days=_AUX_LOOKBACK_DAYS)
    try:
        return _load_with_proxies(
            cache,
            ticker,
            proxy_chain,
            lookback_start,
            end,
            target_start=start,
            target_currency=None,
            asset_currencies={},
            fx_rates={},
            provider=provider,
            offline=offline,
            refresh=refresh,
            optional_proxy=optional_proxy,
        )
    except DoyajiError as err:
        if offline and err.code == "CACHE_MISS":
            return _load_with_proxies(
                cache,
                ticker,
                proxy_chain,
                start,
                end,
                target_start=start,
                target_currency=None,
                asset_currencies={},
                fx_rates={},
                provider=provider,
                offline=offline,
                refresh=refresh,
                optional_proxy=optional_proxy,
            )
        raise


def _load_with_proxies(
    cache: _LazyCache,
    ticker: str,
    proxy_chain: tuple[str, ...],
    start: date,
    end: date,
    *,
    target_start: date,
    target_currency: str | None,
    asset_currencies: Mapping[str, str],
    fx_rates: Mapping[str, Mapping[date, float]],
    provider: Provider,
    offline: bool,
    refresh: bool,
    optional_proxy: bool = False,
) -> tuple[dict[date, float], list[tuple[str, date, date]]]:
    raw_base = _fetch_series(
        cache,
        ticker,
        start,
        end,
        provider=provider,
        offline=offline,
        refresh=refresh,
    )
    stitched = _convert_series_currency(
        raw_base,
        infer_currency(ticker, asset_currencies),
        target_currency,
        fx_rates,
    )
    source_by_date: dict[date, str] = {day: ticker for day in stitched}

    for proxy in proxy_chain:
        needs_prefix = not stitched or min(stitched) > target_start
        interior_gaps = _find_interior_gaps(stitched) if stitched else []
        gap_threshold = _gap_threshold_days(stitched) if stitched else 15
        needs_suffix = bool(stitched) and (end - max(stitched)).days > gap_threshold

        if not needs_prefix and not interior_gaps and not needs_suffix:
            break

        fetch_start = start if needs_prefix else min(g[0] for g in interior_gaps)
        if not needs_prefix and not interior_gaps:
            fetch_start = max(stitched)
        fetch_end = (
            end
            if (not stitched or needs_suffix)
            else (max(g[1] for g in interior_gaps) if interior_gaps else min(stitched))
        )
        if stitched and needs_prefix:
            fetch_start = min(fetch_start, min(stitched))
        if stitched and not needs_prefix:
            fetch_start = fetch_start - timedelta(days=7)

        try:
            raw_proxy = _fetch_series(
                cache,
                proxy,
                fetch_start,
                fetch_end,
                provider=provider,
                offline=offline,
                refresh=refresh,
            )
        except DoyajiError as err:
            if optional_proxy and offline and err.code == "CACHE_MISS" and stitched:
                continue
            raise

        proxy_series = _convert_series_currency(
            raw_proxy,
            infer_currency(proxy, asset_currencies),
            target_currency,
            fx_rates,
        )
        if not proxy_series:
            continue

        if not stitched:
            stitched = dict(proxy_series)
            source_by_date = {day: proxy for day in stitched}
            continue

        if needs_prefix:
            _stitch_prefix(stitched, source_by_date, proxy, proxy_series)

        if interior_gaps:
            _bridge_interior_gaps(stitched, source_by_date, proxy, proxy_series, interior_gaps)

        if needs_suffix:
            _stitch_suffix(stitched, source_by_date, proxy, proxy_series)

    return stitched, _compress_segments(source_by_date)


def _convert_series_currency(
    series: Mapping[date, float],
    src_currency: str,
    target_currency: str | None,
    fx_rates: Mapping[str, Mapping[date, float]],
) -> dict[date, float]:
    if not series or target_currency is None or src_currency == target_currency:
        return dict(series)

    src_fx = fx_rates.get(src_currency) if src_currency != "USD" else None
    dst_fx = fx_rates.get(target_currency) if target_currency != "USD" else None

    src_dates = sorted(src_fx) if src_fx else []
    dst_dates = sorted(dst_fx) if dst_fx else []

    converted: dict[date, float] = {}
    for day in sorted(series):
        factor = 1.0
        if src_fx is not None:
            rate = _asof_lookup(src_fx, src_dates, day)
            if rate is None or rate <= 0.0:
                continue
            factor /= rate
        if dst_fx is not None:
            rate = _asof_lookup(dst_fx, dst_dates, day)
            if rate is None or rate <= 0.0:
                continue
            factor *= rate
        converted[day] = series[day] * factor
    return converted


def _asof_lookup(
    series: Mapping[date, float],
    sorted_dates: Sequence[date],
    target: date,
) -> float | None:
    if target in series:
        return series[target]
    if not sorted_dates or target < sorted_dates[0]:
        return None
    lo, hi = 0, len(sorted_dates) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sorted_dates[mid] <= target:
            lo = mid
        else:
            hi = mid - 1
    return series[sorted_dates[lo]]


def _stitch_prefix(
    stitched: dict[date, float],
    source_by_date: dict[date, str],
    proxy: str,
    proxy_series: Mapping[date, float],
) -> None:
    earliest = min(stitched)
    earlier_dates = [d for d in proxy_series if d < earliest]
    if not earlier_dates:
        return

    anchor = _find_anchor_date(proxy_series, earliest)
    if anchor is None or proxy_series[anchor] <= 0.0:
        return

    ratio = stitched[earliest] / proxy_series[anchor]
    for day in earlier_dates:
        stitched[day] = proxy_series[day] * ratio
        source_by_date[day] = proxy


def _stitch_suffix(
    stitched: dict[date, float],
    source_by_date: dict[date, str],
    proxy: str,
    proxy_series: Mapping[date, float],
) -> None:
    latest = max(stitched)
    later_dates = [d for d in proxy_series if d > latest]
    if not later_dates:
        return

    anchor = _find_anchor_date(proxy_series, latest)
    if anchor is None or proxy_series[anchor] <= 0.0:
        return

    ratio = stitched[latest] / proxy_series[anchor]
    for day in later_dates:
        stitched[day] = proxy_series[day] * ratio
        source_by_date[day] = proxy


def _bridge_interior_gaps(
    stitched: dict[date, float],
    source_by_date: dict[date, str],
    proxy: str,
    proxy_series: Mapping[date, float],
    gaps: Sequence[tuple[date, date]],
) -> None:
    proxy_dates = sorted(proxy_series)
    for d_left, d_right in gaps:
        span_days = (d_right - d_left).days
        if span_days <= 0:
            continue
        p_left = _asof_lookup(proxy_series, proxy_dates, d_left)
        p_right = _asof_lookup(proxy_series, proxy_dates, d_right)
        if p_left is None or p_right is None or p_left <= 0.0 or p_right <= 0.0:
            continue

        val_left = stitched[d_left]
        val_right = stitched[d_right]
        if val_left <= 0.0 or val_right <= 0.0:
            continue

        ratio_end = (val_right / val_left) / (p_right / p_left)
        if ratio_end <= 0.0:
            continue

        for day in proxy_dates:
            if d_left < day < d_right and day not in stitched:
                frac = (day - d_left).days / span_days
                stitched[day] = val_left * (proxy_series[day] / p_left) * (ratio_end**frac)
                source_by_date[day] = proxy


def _gap_threshold_days(series: Mapping[date, float]) -> int:
    if len(series) < 3:
        return 15
    ordered = sorted(series)
    gaps = [(ordered[i] - ordered[i - 1]).days for i in range(1, len(ordered))]
    median_gap = float(np.median(np.asarray(gaps, dtype=np.float64)))
    return max(15, round(median_gap * 2.5))


def _find_interior_gaps(series: Mapping[date, float]) -> list[tuple[date, date]]:
    if len(series) < 2:
        return []
    ordered = sorted(series)
    threshold = _gap_threshold_days(series)
    return [
        (ordered[i - 1], ordered[i])
        for i in range(1, len(ordered))
        if (ordered[i] - ordered[i - 1]).days > threshold
    ]


def _compress_segments(source_by_date: Mapping[date, str]) -> list[tuple[str, date, date]]:
    if not source_by_date:
        return []
    ordered = sorted(source_by_date)
    segments: list[tuple[str, date, date]] = []
    cur_src = source_by_date[ordered[0]]
    seg_start = ordered[0]
    seg_end = ordered[0]

    for day in ordered[1:]:
        src = source_by_date[day]
        if src == cur_src:
            seg_end = day
        else:
            segments.append((cur_src, seg_start, seg_end))
            cur_src = src
            seg_start = day
            seg_end = day
    segments.append((cur_src, seg_start, seg_end))
    return segments


def _find_anchor_date(series: Mapping[date, float], target: date) -> date | None:
    if target in series:
        return target
    before = [d for d in series if d < target]
    return max(before) if before else None


def _align_prices(
    primary: tuple[str, ...],
    aux: tuple[str, ...],
    primary_raw: Mapping[str, Mapping[date, float]],
    aux_raw: Mapping[str, Mapping[date, float]],
    segments_by_ticker: Mapping[str, Sequence[tuple[str, date, date]]],
    *,
    calendar: Calendar,
    benchmark: str | None,
    currency: str | None,
) -> PriceFrame:
    all_raw = {**primary_raw, **aux_raw}
    common_start = max(min(series.keys()) for series in all_raw.values())
    all_dates = _build_calendar_dates(
        primary,
        primary_raw,
        common_start,
        calendar=calendar,
        benchmark=benchmark,
    )

    if not all_dates:
        raise DoyajiError(
            "NO_OVERLAPPING_DATES",
            "Tickers have no overlapping trading dates in the requested period.",
            hint="Use a later --start date, change --calendar, or configure proxy tickers.",
        )

    all_tickers = (*primary, *aux)
    matrix = np.empty((len(all_dates), len(all_tickers)), dtype=np.float64)
    provenance: dict[str, tuple[str, ...]] = {}
    win_start, win_end = all_dates[0], all_dates[-1]

    for col, ticker in enumerate(all_tickers):
        series = all_raw[ticker]
        last_price = _last_price_on_or_before(series, win_start)
        for row, day in enumerate(all_dates):
            if day in series:
                last_price = series[day]
            matrix[row, col] = last_price

    for ticker, segs in segments_by_ticker.items():
        clipped = _clip_provenance(segs, win_start, win_end)
        if clipped:
            provenance[ticker] = clipped

    warnings = _detect_alignment_warnings(primary, primary_raw, all_dates)

    return PriceFrame(
        dates=tuple(all_dates),
        tickers=all_tickers,
        prices=matrix,
        provenance=provenance,
        currency=currency,
        warnings=tuple(warnings),
    )


def _build_calendar_dates(
    primary: tuple[str, ...],
    primary_raw: Mapping[str, Mapping[date, float]],
    common_start: date,
    *,
    calendar: Calendar,
    benchmark: str | None,
) -> list[date]:
    if calendar is Calendar.BENCHMARK:
        if not benchmark or benchmark not in primary_raw:
            raise DoyajiError(
                "INVALID_CALENDAR",
                "Calendar mode 'benchmark' requires a loaded benchmark ticker.",
                hint="Pass --benchmark TICKER or use --calendar union|intersection.",
            )
        return sorted(d for d in primary_raw[benchmark] if d >= common_start)

    if calendar is Calendar.INTERSECTION:
        date_sets = [{d for d in primary_raw[t] if d >= common_start} for t in primary]
        return sorted(set.intersection(*date_sets))

    return sorted({d for series in primary_raw.values() for d in series if d >= common_start})


def _detect_alignment_warnings(
    primary: tuple[str, ...],
    primary_raw: Mapping[str, Mapping[date, float]],
    all_dates: Sequence[date],
) -> list[str]:
    warnings: list[str] = []
    bar_freq, _ = infer_bar_frequency(all_dates)
    min_gap_bars = _DAILY_GAP_BARS if bar_freq == "daily" else _PERIODIC_GAP_BARS

    for ticker in primary:
        observed = primary_raw[ticker]
        run_start: date | None = None
        run_end: date | None = None
        run_len = 0

        for day in all_dates:
            if day in observed:
                if run_len >= min_gap_bars and run_start is not None and run_end is not None:
                    warnings.append(
                        f"Data gap detected in {ticker}: "
                        f"{run_start.isoformat()}..{run_end.isoformat()} "
                        f"({run_len} missing bars forward-filled)."
                    )
                run_start = None
                run_end = None
                run_len = 0
            else:
                if run_start is None:
                    run_start = day
                run_end = day
                run_len += 1

        if run_len >= min_gap_bars and run_start is not None and run_end is not None:
            warnings.append(
                f"Data gap detected in {ticker}: "
                f"{run_start.isoformat()}..{run_end.isoformat()} "
                f"({run_len} missing bars forward-filled)."
            )

    if bar_freq == "daily":
        regions = sorted({infer_market_region(t) for t in primary})
        if len(regions) >= 2:
            warnings.append(
                f"Mixed market timezones detected ({', '.join(regions)}): "
                "daily correlations and beta may be understated due to close-time lag."
            )

    return warnings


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


def _normalize_currencies(
    asset_currencies: Mapping[str, str] | None,
) -> dict[str, str]:
    if not asset_currencies:
        return {}
    normalized: dict[str, str] = {}
    for raw_ticker, raw_ccy in asset_currencies.items():
        ticker = raw_ticker.strip().upper()
        ccy = raw_ccy.strip().upper()
        if not ticker or not ccy:
            raise DoyajiError(
                "INVALID_CURRENCY",
                f"Invalid asset currency mapping '{raw_ticker}={raw_ccy}'.",
            )
        normalized[ticker] = ccy
    return normalized


def _resolve_calendar(calendar: Calendar | str, benchmark: str | None) -> Calendar:
    try:
        resolved = Calendar(calendar)
    except ValueError as err:
        raise DoyajiError(
            "INVALID_CALENDAR",
            f"Invalid calendar mode '{calendar}'.",
            hint="Supported modes: union, intersection, benchmark.",
        ) from err
    if resolved is Calendar.BENCHMARK and not benchmark:
        raise DoyajiError(
            "INVALID_CALENDAR",
            "Calendar mode 'benchmark' requires a benchmark ticker.",
            hint="Pass --benchmark TICKER or use --calendar union|intersection.",
        )
    return resolved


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
