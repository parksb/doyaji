import sys
from collections.abc import Mapping
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from doyaji.data import cache_status, clear_cache, load
from doyaji.models import DoyajiError


class FakeProvider:
    def __init__(self, store: dict[str, dict[date, float]]) -> None:
        self.store = store
        self.calls: list[tuple[str, date, date]] = []

    def fetch(self, ticker: str, start: date, end: date) -> Mapping[date, float]:
        self.calls.append((ticker, start, end))
        return {d: p for d, p in self.store.get(ticker, {}).items() if start <= d <= end}


def _daily_series(start: date, count: int, base: float, step: float) -> dict[date, float]:
    return {start + timedelta(days=i): base + i * step for i in range(count)}


def test_load_caches_incrementally_and_avoids_refetch(tmp_path: Path) -> None:
    cache_db = tmp_path / "prices.db"
    provider = FakeProvider({"VOO": _daily_series(date(2024, 1, 1), 15, 100.0, 1.0)})

    frame1 = load(
        ["VOO"], date(2024, 1, 3), date(2024, 1, 10), provider=provider, cache_path=cache_db
    )
    assert len(frame1) == 8
    assert len(provider.calls) == 1

    frame2 = load(
        ["VOO"], date(2024, 1, 3), date(2024, 1, 10), provider=provider, cache_path=cache_db
    )
    assert np.array_equal(frame1.prices, frame2.prices)
    assert len(provider.calls) == 1

    frame3 = load(
        ["VOO"], date(2024, 1, 1), date(2024, 1, 12), provider=provider, cache_path=cache_db
    )
    assert len(frame3) == 12
    assert provider.calls[1:] == [
        ("VOO", date(2024, 1, 1), date(2024, 1, 2)),
        ("VOO", date(2024, 1, 11), date(2024, 1, 12)),
    ]


def test_load_forward_fills_holidays_and_trims_to_common_start(tmp_path: Path) -> None:
    cache_db = tmp_path / "prices.db"
    provider = FakeProvider(
        {
            "US": {
                date(2024, 1, 2): 100.0,
                date(2024, 1, 3): 102.0,
                date(2024, 1, 4): 104.0,
            },
            "KR": {
                date(2024, 1, 3): 50.0,
                date(2024, 1, 5): 55.0,
            },
        }
    )

    frame = load(
        ["US", "KR"],
        date(2024, 1, 1),
        date(2024, 1, 6),
        provider=provider,
        cache_path=cache_db,
    )

    assert frame.dates == (date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5))
    assert frame.series("US").tolist() == [102.0, 104.0, 104.0]
    assert frame.series("KR").tolist() == [50.0, 50.0, 55.0]


def test_offline_raises_structured_error_on_cache_miss(tmp_path: Path) -> None:
    cache_db = tmp_path / "prices.db"

    with pytest.raises(DoyajiError) as exc_info:
        load(["VOO"], date(2024, 1, 1), date(2024, 1, 10), offline=True, cache_path=cache_db)

    assert exc_info.value.code == "CACHE_MISS"
    assert exc_info.value.hint is not None


def test_cache_status_and_clear_cache(tmp_path: Path) -> None:
    cache_db = tmp_path / "prices.db"
    provider = FakeProvider(
        {
            "VOO": _daily_series(date(2024, 1, 1), 5, 100.0, 1.0),
            "VGIT": _daily_series(date(2024, 1, 1), 5, 50.0, 0.5),
        }
    )
    load(
        ["VOO", "VGIT"], date(2024, 1, 1), date(2024, 1, 5), provider=provider, cache_path=cache_db
    )

    entries = cache_status(cache_db)
    assert [e.ticker for e in entries] == ["VGIT", "VOO"]
    assert all(e.rows == 5 for e in entries)

    deleted = clear_cache(["VOO"], cache_path=cache_db)
    assert deleted == 5
    assert [e.ticker for e in cache_status(cache_db)] == ["VGIT"]

    assert clear_cache(cache_path=cache_db) == 5
    assert cache_status(cache_db) == []


def test_cache_hit_does_not_import_yfinance_or_pandas(tmp_path: Path) -> None:
    cache_db = tmp_path / "prices.db"
    provider = FakeProvider({"VOO": _daily_series(date(2024, 1, 1), 5, 100.0, 1.0)})
    load(["VOO"], date(2024, 1, 1), date(2024, 1, 5), provider=provider, cache_path=cache_db)

    load(["VOO"], date(2024, 1, 1), date(2024, 1, 5), offline=True, cache_path=cache_db)
    assert "yfinance" not in sys.modules
    assert "pandas" not in sys.modules


def test_proxy_chain_back_adjusts_seamlessly_and_tracks_provenance(tmp_path: Path) -> None:
    cache_db = tmp_path / "prices.db"
    provider = FakeProvider(
        {
            "GLDM": {
                date(2024, 1, 5): 40.0,
                date(2024, 1, 6): 44.0,
            },
            "GLD": {
                date(2024, 1, 3): 160.0,
                date(2024, 1, 4): 180.0,
                date(2024, 1, 5): 200.0,
            },
            "GOLD": {
                date(2024, 1, 1): 800.0,
                date(2024, 1, 2): 1600.0,
                date(2024, 1, 3): 1600.0,
            },
        }
    )

    frame = load(
        ["GLDM"],
        date(2024, 1, 1),
        date(2024, 1, 6),
        proxies={"GLDM": ["GLD", "GOLD"]},
        provider=provider,
        cache_path=cache_db,
    )

    assert len(frame) == 6
    assert frame.series("GLDM").tolist() == pytest.approx([16.0, 32.0, 32.0, 36.0, 40.0, 44.0])
    assert frame.provenance["GLDM"] == (
        "GOLD:2024-01-01..2024-01-02",
        "GLD:2024-01-03..2024-01-04",
        "GLDM:2024-01-05..2024-01-06",
    )


def test_proxy_rejects_self_reference(tmp_path: Path) -> None:
    with pytest.raises(DoyajiError) as exc_info:
        load(
            ["GLDM"],
            date(2024, 1, 1),
            date(2024, 1, 6),
            proxies={"GLDM": ["GLDM"]},
            cache_path=tmp_path / "prices.db",
        )
    assert exc_info.value.code == "INVALID_PROXY"


def test_csv_provider_loads_fred_and_standard_csv_files(tmp_path: Path) -> None:
    csv_dir = tmp_path / "csvs"
    csv_dir.mkdir()
    (csv_dir / "VOO.csv").write_text(
        "Date,Close,Adj Close\n2024-01-02,100,101\n2024-01-03,102,105\n",
        encoding="utf-8",
    )
    (csv_dir / "FRED_CPIAUCSL.csv").write_text(
        "observation_date,CPIAUCSL\n2024-01-01,300.0\n2024-01-02,.\n2024-01-03,306.0\n",
        encoding="utf-8",
    )

    frame = load(
        ["VOO", "FRED:CPIAUCSL"],
        date(2024, 1, 1),
        date(2024, 1, 5),
        csv_dir=csv_dir,
        cache_path=tmp_path / "prices.db",
    )

    assert frame.dates == (date(2024, 1, 2), date(2024, 1, 3))
    assert frame.series("VOO").tolist() == [101.0, 105.0]
    assert frame.series("FRED:CPIAUCSL").tolist() == [300.0, 306.0]


def test_empty_fetch_does_not_poison_cache_coverage(tmp_path: Path) -> None:
    cache_db = tmp_path / "prices.db"
    failing = FakeProvider({})
    with pytest.raises(DoyajiError) as exc_info:
        load(["VOO"], date(2024, 1, 1), date(2024, 1, 5), provider=failing, cache_path=cache_db)
    assert exc_info.value.code == "NO_PRICE_DATA"

    healthy = FakeProvider({"VOO": _daily_series(date(2024, 1, 1), 5, 100.0, 1.0)})
    frame = load(
        ["VOO"],
        date(2024, 1, 1),
        date(2024, 1, 5),
        provider=healthy,
        cache_path=cache_db,
    )
    assert len(frame) == 5
    assert len(healthy.calls) == 1


def test_local_csv_bypasses_sqlite_cache_and_works_offline(tmp_path: Path) -> None:
    csv_dir = tmp_path / "csvs"
    csv_dir.mkdir()
    voo_csv = csv_dir / "VOO.csv"
    voo_csv.write_text("Date,Close\n2024-01-02,100.0\n2024-01-03,105.0\n", encoding="utf-8")
    (csv_dir / "FRED_DTB3.csv").write_text(
        "observation_date,DTB3\n2024-01-02,0.0\n2024-01-03,5.0\n",
        encoding="utf-8",
    )
    cache_db = tmp_path / "prices.db"

    frame1 = load(
        ["VOO"],
        date(2024, 1, 2),
        date(2024, 1, 3),
        aux_tickers=["FRED:DTB3"],
        csv_dir=csv_dir,
        offline=True,
        cache_path=cache_db,
    )
    assert frame1.series("VOO").tolist() == [100.0, 105.0]
    assert frame1.series("FRED:DTB3").tolist() == [0.0, 5.0]
    assert not cache_db.exists()

    voo_csv.write_text("Date,Close\n2024-01-02,200.0\n2024-01-03,220.0\n", encoding="utf-8")
    frame2 = load(
        ["VOO"],
        date(2024, 1, 2),
        date(2024, 1, 3),
        csv_dir=csv_dir,
        offline=True,
        cache_path=cache_db,
    )
    assert frame2.series("VOO").tolist() == [200.0, 220.0]


def test_aux_tickers_do_not_expand_trading_calendar(tmp_path: Path) -> None:
    cache_db = tmp_path / "prices.db"
    provider = FakeProvider(
        {
            "VOO": {
                date(2024, 1, 2): 100.0,
                date(2024, 1, 3): 102.0,
                date(2024, 1, 4): 104.0,
                date(2024, 1, 5): 106.0,
            },
            "FRED:CPIAUCSL": {
                date(2024, 1, 1): 300.0,
                date(2024, 1, 6): 303.0,
            },
            "FRED:DTB3": {
                date(2024, 1, 1): 5.0,
                date(2024, 1, 2): 5.1,
                date(2024, 1, 6): 5.2,
                date(2024, 1, 7): 5.2,
            },
        }
    )

    frame = load(
        ["VOO"],
        date(2024, 1, 2),
        date(2024, 1, 7),
        aux_tickers=["FRED:CPIAUCSL", "FRED:DTB3"],
        provider=provider,
        cache_path=cache_db,
    )

    assert frame.dates == (
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 4),
        date(2024, 1, 5),
    )
    assert frame.series("FRED:CPIAUCSL").tolist() == [300.0, 300.0, 300.0, 300.0]
    assert frame.series("FRED:DTB3").tolist() == [5.1, 5.1, 5.1, 5.1]


def test_calendar_modes_and_mixed_timezone_warning(tmp_path: Path) -> None:
    cache_db = tmp_path / "prices.db"
    provider = FakeProvider(
        {
            "IVV": {
                date(2024, 1, 2): 100.0,
                date(2024, 1, 3): 101.0,
                date(2024, 1, 4): 102.0,
            },
            "360200.KS": {
                date(2024, 1, 2): 10_000.0,
                date(2024, 1, 4): 10_200.0,
                date(2024, 1, 5): 10_300.0,
            },
        }
    )

    inter = load(
        ["IVV", "360200.KS"],
        date(2024, 1, 2),
        date(2024, 1, 5),
        calendar="intersection",
        provider=provider,
        cache_path=cache_db,
    )
    assert inter.dates == (date(2024, 1, 2), date(2024, 1, 4))
    assert any("Mixed market timezones" in w for w in inter.warnings)

    bench = load(
        ["IVV", "360200.KS"],
        date(2024, 1, 2),
        date(2024, 1, 5),
        calendar="benchmark",
        benchmark="IVV",
        provider=provider,
        cache_path=cache_db,
    )
    assert bench.dates == (date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4))

    with pytest.raises(DoyajiError) as exc_info:
        load(
            ["IVV"],
            date(2024, 1, 2),
            date(2024, 1, 5),
            calendar="benchmark",
            provider=provider,
            cache_path=cache_db,
        )
    assert exc_info.value.code == "INVALID_CALENDAR"


def test_multi_currency_normalization_cross_proxy_and_fx_fallback(tmp_path: Path) -> None:
    cache_db = tmp_path / "prices.db"
    provider = FakeProvider(
        {
            "360200.KS": {
                date(2004, 1, 5): 13_000.0,
                date(2004, 1, 6): 14_300.0,
            },
            "IVV": {
                date(2003, 1, 2): 100.0,
                date(2003, 1, 3): 100.0,
                date(2004, 1, 5): 100.0,
                date(2004, 1, 6): 100.0,
            },
            "KRW=X": {
                date(2004, 1, 5): 1300.0,
                date(2004, 1, 6): 1430.0,
            },
            "FRED:DEXKOUS": {
                date(2003, 1, 2): 1200.0,
                date(2003, 1, 3): 1260.0,
                date(2004, 1, 5): 1300.0,
            },
        }
    )

    frame = load(
        ["360200.KS", "IVV"],
        date(2003, 1, 2),
        date(2004, 1, 6),
        proxies={"360200.KS": ["IVV"]},
        currency="KRW",
        provider=provider,
        cache_path=cache_db,
    )

    assert frame.currency == "KRW"
    assert frame.series("IVV").tolist() == pytest.approx(
        [120_000.0, 126_000.0, 130_000.0, 143_000.0]
    )
    assert frame.series("360200.KS").tolist() == pytest.approx(
        [12_000.0, 12_600.0, 13_000.0, 14_300.0]
    )
    assert "KRW=X" in frame.provenance
    assert any("FRED:DEXKOUS" in seg for seg in frame.provenance["KRW=X"])


def test_mid_series_gap_warning_and_proxy_bridging(tmp_path: Path) -> None:
    cache_db = tmp_path / "prices.db"
    days = [date(2024, 1, 1) + timedelta(days=i) for i in range(45)]
    bench = {d: 100.0 * (0.8 if 12 <= i <= 28 else 1.0) for i, d in enumerate(days)}
    gapped = {d: bench[d] * 10.0 for i, d in enumerate(days) if i < 10 or i > 30}
    provider = FakeProvider({"069500.KS": gapped, "^KS200": bench, "136340.KS": bench})

    unbridged = load(
        ["069500.KS", "136340.KS"],
        days[0],
        days[-1],
        currency="KRW",
        provider=provider,
        cache_path=cache_db,
    )
    assert any("Data gap detected in 069500.KS" in w for w in unbridged.warnings)
    assert unbridged.series("069500.KS")[20] == pytest.approx(1000.0)

    bridged = load(
        ["069500.KS", "136340.KS"],
        days[0],
        days[-1],
        proxies={"069500.KS": ["^KS200"]},
        currency="KRW",
        provider=provider,
        cache_path=cache_db,
    )
    assert not any("Data gap detected in 069500.KS" in w for w in bridged.warnings)
    assert bridged.series("069500.KS")[20] == pytest.approx(800.0)
    assert len(bridged.provenance["069500.KS"]) == 3
    assert "^KS200:" in bridged.provenance["069500.KS"][1]
