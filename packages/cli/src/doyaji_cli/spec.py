from __future__ import annotations

import datetime
import inspect
from collections.abc import Sequence
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import msgspec

from doyaji.backtest import ScenarioInput
from doyaji.models import Cadence, Contribution, DoyajiError, PortfolioSpec, Rebalance
from doyaji.strategy import Allocation, Composite, Strategy, adapt


def parse_scenario(
    raw: str,
    *,
    normalize: bool = False,
    rebalance: Rebalance | None = None,
    drift_band: float | None = None,
    initial_capital: float | None = None,
    fee_bps: float | None = None,
    slippage_bps: float | None = None,
    fractional: bool | None = None,
    monthly_add: float | None = None,
    benchmark: str | None = None,
    tickers: Sequence[str] = (),
) -> tuple[str, ScenarioInput]:
    """Resolve an inline weight string, TOML file, or Python path:symbol into a scenario."""
    label, target = _split_label(raw)
    contribution = (
        Contribution(amount=monthly_add, cadence=Cadence.MONTHLY)
        if monthly_add is not None and monthly_add != 0
        else None
    )

    if _is_python_target(target):
        strategy = _load_python_strategy(target, label=label, tickers=tickers)
        resolved_name = label or getattr(strategy, "name", target)
        return str(resolved_name), strategy

    if _is_toml_target(target):
        loaded = _load_toml_target(
            Path(target),
            label=label,
            normalize=normalize,
            rebalance=rebalance,
            drift_band=drift_band,
            initial_capital=initial_capital,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            fractional=fractional,
            contribution=contribution,
            benchmark=benchmark,
        )
        return loaded.name, loaded

    spec = _parse_inline_spec(
        target,
        label=label,
        normalize=normalize,
        rebalance=rebalance,
        drift_band=drift_band,
        initial_capital=initial_capital,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        fractional=fractional,
        contribution=contribution,
        benchmark=benchmark,
    )
    return spec.name, spec


def parse_date(raw: str | None) -> datetime.date | None:
    """Parse an ISO-8601 YYYY-MM-DD date string."""
    if raw is None:
        return None
    try:
        return datetime.date.fromisoformat(raw.strip())
    except ValueError as err:
        raise DoyajiError(
            "INVALID_DATE",
            f"Invalid date '{raw}'. Expected YYYY-MM-DD.",
            hint="Use ISO format such as 2020-01-01.",
        ) from err


def parse_rolling(raw: str | None) -> tuple[int, ...]:
    """Parse a comma-separated list of rolling window years, e.g. '3,5,10'."""
    if not raw:
        return ()

    years: list[int] = []
    for token in raw.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        try:
            value = int(cleaned)
        except ValueError as err:
            raise DoyajiError(
                "INVALID_ROLLING",
                f"Invalid rolling year '{cleaned}'.",
                hint="Pass positive integers separated by commas, e.g. --rolling 3,5,10.",
            ) from err
        if value <= 0:
            raise DoyajiError("INVALID_ROLLING", f"Rolling year must be positive (got {value}).")
        years.append(value)
    return tuple(years)


def parse_include(raw: str | None) -> tuple[bool, bool]:
    """Parse --include flags ('series', 'trades') into (include_series, include_trades)."""
    if not raw:
        return False, False

    allowed = {"series", "trades"}
    selected = {part.strip().lower() for part in raw.split(",") if part.strip()}
    unknown = selected - allowed
    if unknown:
        raise DoyajiError(
            "INVALID_INCLUDE",
            f"Unknown --include values: {', '.join(sorted(unknown))}.",
            hint="Supported values: series, trades.",
        )
    return "series" in selected, "trades" in selected


def parse_tickers(raw: str | None) -> tuple[str, ...]:
    """Parse a comma-separated ticker list."""
    if not raw:
        return ()
    return tuple(t.strip().upper() for t in raw.split(",") if t.strip())


def parse_proxies(raw: Sequence[str] | None) -> dict[str, tuple[str, ...]]:
    """Parse proxy specs like ['GLDM=GLD,GC=F', 'VOO=SPY'] into a ticker-to-chain map."""
    if not raw:
        return {}

    result: dict[str, tuple[str, ...]] = {}
    for entry in raw:
        for chunk in entry.split(";"):
            text = chunk.strip()
            if not text:
                continue
            if "=" not in text:
                raise DoyajiError(
                    "INVALID_PROXY",
                    f"Invalid proxy specification '{text}'.",
                    hint="Use TARGET=PROXY1,PROXY2 format, e.g. --proxy GLDM=GLD,GC=F.",
                )
            target_raw, chain_raw = text.split("=", 1)
            target = target_raw.strip().upper()
            chain = tuple(t.strip().upper() for t in chain_raw.split(",") if t.strip())
            if not target or not chain:
                raise DoyajiError(
                    "INVALID_PROXY",
                    f"Proxy specification '{text}' requires both target and fallback tickers.",
                )
            result[target] = chain
    return result


def parse_asset_currencies(raw: Sequence[str] | None) -> dict[str, str]:
    """Parse asset currency overrides like ['GOLD_KR=KRW', 'VWRA.L=USD'] into a map."""
    if not raw:
        return {}

    result: dict[str, str] = {}
    for entry in raw:
        for chunk in entry.split(";"):
            text = chunk.strip()
            if not text:
                continue
            if "=" not in text:
                raise DoyajiError(
                    "INVALID_CURRENCY",
                    f"Invalid asset currency specification '{text}'.",
                    hint="Use TICKER=CURRENCY format, e.g. --asset-currency MY_GOLD=KRW.",
                )
            ticker_raw, ccy_raw = text.split("=", 1)
            ticker = ticker_raw.strip().upper()
            ccy = ccy_raw.strip().upper()
            if not ticker or not ccy:
                raise DoyajiError(
                    "INVALID_CURRENCY",
                    f"Asset currency specification '{text}' requires both ticker and currency.",
                )
            result[ticker] = ccy
    return result


def _split_label(raw: str) -> tuple[str | None, str]:
    text = raw.strip()
    if "=" not in text or Path(text).is_file():
        return None, text
    head, tail = text.split("=", 1)
    label, target = head.strip(), tail.strip()
    if not label or not target or ":" in label:
        return None, text
    if "/" not in label or ":" in target or _is_toml_target(target) or _is_python_target(target):
        return label, target
    return None, text


def _is_python_target(target: str) -> bool:
    return ".py:" in target


def _is_toml_target(target: str) -> bool:
    return target.endswith(".toml") or Path(target).is_file()


def _load_python_strategy(
    target: str,
    *,
    label: str | None,
    tickers: Sequence[str],
) -> Strategy:
    file_part, symbol_name = target.rsplit(":", 1)
    path = Path(file_part).expanduser().resolve()
    if not path.is_file():
        raise DoyajiError(
            "STRATEGY_FILE_NOT_FOUND",
            f"Strategy file not found: {path}",
            hint="Verify the path in <file.py>:<SymbolName>.",
        )

    mod_spec = spec_from_file_location(path.stem, path)
    if mod_spec is None or mod_spec.loader is None:
        raise DoyajiError("STRATEGY_LOAD_FAILED", f"Could not load Python module: {path}")

    module = module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)

    if not hasattr(module, symbol_name):
        raise DoyajiError(
            "STRATEGY_SYMBOL_NOT_FOUND",
            f"Symbol '{symbol_name}' was not found in {path.name}.",
            hint="Pass the exact class or function name after ':'.",
        )

    obj = getattr(module, symbol_name)
    instance = obj() if inspect.isclass(obj) else obj
    return adapt(instance, name=label or symbol_name, tickers=tickers)


class _SleeveConfig(msgspec.Struct, frozen=True):
    weight: float
    target: str


class _CompositeFileSpec(msgspec.Struct, frozen=True, kw_only=True):
    sleeves: dict[str, _SleeveConfig]
    name: str = "composite"
    rebalance: Rebalance = Rebalance.NONE


def _load_toml_target(
    path: Path,
    *,
    label: str | None,
    normalize: bool,
    rebalance: Rebalance | None,
    drift_band: float | None,
    initial_capital: float | None,
    fee_bps: float | None,
    slippage_bps: float | None,
    fractional: bool | None,
    contribution: Contribution | None,
    benchmark: str | None,
) -> PortfolioSpec | Composite:
    resolved = path.expanduser()
    if not resolved.is_file():
        raise DoyajiError(
            "CONFIG_NOT_FOUND",
            f"Portfolio config file not found: {resolved}",
            hint="Create one with `doyaji init portfolio.toml` or pass inline weights.",
        )

    raw_bytes = resolved.read_bytes()
    raw_doc = msgspec.toml.decode(raw_bytes)
    if isinstance(raw_doc, dict) and "sleeves" in raw_doc:
        return _decode_composite_toml(
            raw_bytes,
            base_dir=resolved.parent,
            label=label,
            normalize=normalize,
            rebalance=rebalance,
        )

    try:
        spec = msgspec.toml.decode(raw_bytes, type=PortfolioSpec, strict=False)
    except (msgspec.DecodeError, msgspec.ValidationError) as err:
        raise DoyajiError(
            "INVALID_CONFIG",
            f"Failed to parse {resolved}: {err}",
            hint="Run `doyaji schema portfolio` to inspect valid TOML fields.",
        ) from err

    updated = msgspec.structs.replace(
        spec,
        name=label or spec.name,
        rebalance=rebalance if rebalance is not None else spec.rebalance,
        drift_band=drift_band if drift_band is not None else spec.drift_band,
        initial_capital=initial_capital if initial_capital is not None else spec.initial_capital,
        fee_bps=fee_bps if fee_bps is not None else spec.fee_bps,
        slippage_bps=slippage_bps if slippage_bps is not None else spec.slippage_bps,
        fractional=fractional if fractional is not None else spec.fractional,
        contribution=contribution if contribution is not None else spec.contribution,
        benchmark=benchmark if benchmark is not None else spec.benchmark,
    )
    return updated.validated(normalize=normalize)


def _decode_composite_toml(
    raw_bytes: bytes,
    *,
    base_dir: Path,
    label: str | None,
    normalize: bool,
    rebalance: Rebalance | None,
) -> Composite:
    try:
        comp_spec = msgspec.toml.decode(raw_bytes, type=_CompositeFileSpec, strict=False)
    except (msgspec.DecodeError, msgspec.ValidationError) as err:
        raise DoyajiError("INVALID_CONFIG", f"Failed to parse composite config: {err}") from err

    sleeves: dict[str, Strategy] = {}
    weights: dict[str, float] = {}
    for sleeve_name, sleeve_cfg in comp_spec.sleeves.items():
        target = _resolve_sleeve_target(sleeve_cfg.target, base_dir)
        _, parsed = parse_scenario(target, normalize=normalize)
        if isinstance(parsed, PortfolioSpec):
            sleeves[sleeve_name] = Allocation(
                parsed.weights,
                rebalance=parsed.rebalance,
                drift_band=parsed.drift_band,
                name=sleeve_name,
            )
        else:
            sleeves[sleeve_name] = adapt(parsed, name=sleeve_name)
        weights[sleeve_name] = sleeve_cfg.weight

    return Composite(
        sleeves,
        weights=weights,
        rebalance=rebalance if rebalance is not None else comp_spec.rebalance,
        name=label or comp_spec.name,
        normalize=normalize,
    )


def _resolve_sleeve_target(raw_target: str, base_dir: Path) -> str:
    target = raw_target.strip()
    if target.endswith(".toml") and not Path(target).is_absolute():
        return str((base_dir / target).resolve())
    if _is_python_target(target):
        file_part, symbol_name = target.rsplit(":", 1)
        if not Path(file_part).is_absolute():
            return f"{(base_dir / file_part).resolve()}:{symbol_name}"
    return target


def _parse_inline_spec(
    target: str,
    *,
    label: str | None,
    normalize: bool,
    rebalance: Rebalance | None,
    drift_band: float | None,
    initial_capital: float | None,
    fee_bps: float | None,
    slippage_bps: float | None,
    fractional: bool | None,
    contribution: Contribution | None,
    benchmark: str | None,
) -> PortfolioSpec:
    weights: dict[str, float] = {}
    for item in target.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        if ":" not in cleaned:
            raise DoyajiError(
                "INVALID_SPEC",
                f"Invalid inline allocation item '{cleaned}'.",
                hint="Use TICKER:WEIGHT pairs like 'VOO:60,VGIT:40' or pass a .toml file.",
            )
        raw_ticker, raw_weight = cleaned.split(":", 1)
        try:
            value = float(raw_weight.strip())
        except ValueError as err:
            raise DoyajiError(
                "INVALID_WEIGHT",
                f"Invalid numeric weight '{raw_weight}' for '{raw_ticker}'.",
            ) from err
        ticker = raw_ticker.strip().upper()
        weights[ticker] = weights.get(ticker, 0.0) + value

    total = sum(weights.values())
    if not normalize and 1.0 < total <= 100.0 + 1e-6 and all(v > 1.0 for v in weights.values()):
        weights = {k: v / 100.0 for k, v in weights.items()}

    spec = PortfolioSpec(
        name=label or _default_inline_name(weights),
        weights=weights,
        rebalance=rebalance or Rebalance.QUARTERLY,
        drift_band=drift_band,
        initial_capital=initial_capital if initial_capital is not None else 100_000.0,
        fee_bps=fee_bps if fee_bps is not None else 0.0,
        slippage_bps=slippage_bps if slippage_bps is not None else 0.0,
        fractional=fractional if fractional is not None else True,
        contribution=contribution,
        benchmark=benchmark,
    )
    return spec.validated(normalize=normalize)


def _default_inline_name(weights: dict[str, float]) -> str:
    parts = [f"{ticker}:{round(weight * 100):g}" for ticker, weight in weights.items()]
    return ",".join(parts[:4]) + (",..." if len(parts) > 4 else "")
