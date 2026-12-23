from __future__ import annotations

import csv
import importlib
import io
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Protocol

from doyaji.models import DoyajiError


class Provider(Protocol):
    """Market data source returning adjusted daily close prices keyed by date."""

    def fetch(self, ticker: str, start: date, end: date) -> Mapping[date, float]: ...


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
        allow_zero = ticker.startswith("FRED:") or ticker.startswith("^")
        return _parse_csv_text(path.read_text(encoding="utf-8"), start, end, allow_zero=allow_zero)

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
        return _parse_csv_text(text, start, end, allow_zero=True)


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
        return {ts.date(): float(val) for ts, val in series.items() if float(val) > 0}


class YahooProvider:
    """Fetch adjusted daily close prices from Yahoo Finance (lazy-imports yfinance)."""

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
        return {ts.date(): float(val) for ts, val in closes.items() if float(val) > 0}


class RouterProvider:
    """Route tickers to local CSV, FRED, KRX, or Yahoo providers automatically."""

    def __init__(self, *, csv_dir: Path | None = None) -> None:
        self._csv = CsvProvider(csv_dir) if csv_dir is not None else None
        self._fred = FredProvider()
        self._fdr = FdrProvider()
        self._yahoo = YahooProvider()

    def is_local(self, ticker: str) -> bool:
        """Return True if ticker resolves to a local CSV file."""
        return self._csv is not None and self._csv.has_ticker(ticker)

    def fetch(self, ticker: str, start: date, end: date) -> Mapping[date, float]:
        if self._csv is not None and self._csv.has_ticker(ticker):
            return self._csv.fetch(ticker, start, end)
        if ticker.startswith("FRED:"):
            return self._fred.fetch(ticker, start, end)
        if ticker.startswith("KRX:"):
            return self._fdr.fetch(ticker, start, end)
        return self._yahoo.fetch(ticker, start, end)


def _parse_csv_text(
    text: str,
    start: date,
    end: date,
    *,
    allow_zero: bool = False,
) -> dict[date, float]:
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
        valid_price = price >= 0.0 if allow_zero else price > 0.0
        if start <= day <= end and valid_price:
            series[day] = price
    return series


def _pick_column(fieldnames: Sequence[str], preferred: Sequence[str], *, fallback: int) -> str:
    lower_map = {name.strip().lower(): name for name in fieldnames}
    for candidate in preferred:
        if candidate in lower_map:
            return lower_map[candidate]
    return fieldnames[fallback]
