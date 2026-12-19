from datetime import date

import msgspec
import pytest

from doyaji.models import (
    DoyajiError,
    Drawdown,
    PortfolioSpec,
    Rebalance,
    Result,
    SeriesPoint,
    Summary,
    schema_for,
)


def test_portfolio_spec_validates_and_normalizes() -> None:
    spec = PortfolioSpec(weights={" voo ": 60, "vgit": 40}, benchmark=" spy ")
    validated = spec.validated(normalize=True)

    assert validated.weights == {"VOO": pytest.approx(0.6), "VGIT": pytest.approx(0.4)}
    assert validated.benchmark == "SPY"
    assert validated.rebalance is Rebalance.QUARTERLY


def test_portfolio_spec_rejects_weights_exceeding_one() -> None:
    spec = PortfolioSpec(weights={"VOO": 0.7, "VGIT": 0.5})

    with pytest.raises(DoyajiError) as exc_info:
        spec.validated()

    assert exc_info.value.code == "WEIGHTS_EXCEED_ONE"
    assert exc_info.value.hint is not None


def test_portfolio_spec_rejects_invalid_date_range() -> None:
    spec = PortfolioSpec(
        weights={"VOO": 1.0},
        start=date(2025, 1, 1),
        end=date(2024, 1, 1),
    )

    with pytest.raises(DoyajiError) as exc_info:
        spec.validated()

    assert exc_info.value.code == "INVALID_DATE_RANGE"


def test_result_compact_omits_series_by_default() -> None:
    summary = Summary(
        total_return=0.1,
        cagr=0.1,
        twrr=0.1,
        xirr=0.1,
        dietz=0.1,
        mdd=Drawdown(depth=-0.05, peak=date(2024, 1, 2), trough=date(2024, 3, 1)),
        volatility=0.12,
        sharpe=0.8,
        sortino=1.1,
    )
    result = Result(
        name="demo",
        start=date(2024, 1, 2),
        end=date(2024, 12, 31),
        days=364,
        currency="USD",
        initial_capital=100_000.0,
        final_equity=110_000.0,
        net_contributed=100_000.0,
        summary=summary,
        series=[SeriesPoint(date=date(2024, 1, 2), equity=100_000.0, nav=1000.0, drawdown=0.0)],
    )

    compact = result.compact()
    assert compact.series == []
    assert len(result.compact(include_series=True).series) == 1

    encoded = msgspec.json.encode(compact)
    decoded = msgspec.json.decode(encoded, type=Result)
    assert decoded.name == "demo"


def test_schema_for_returns_valid_json_schema() -> None:
    for kind in ("portfolio", "result", "comparison"):
        schema = schema_for(kind)
        assert "$ref" in schema or "properties" in schema
