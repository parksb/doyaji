from doyaji.account import Account
from doyaji.backtest import compare, run
from doyaji.data import CacheEntry, Provider, cache_status, clear_cache, default_cache_path, load
from doyaji.metrics import summarize
from doyaji.models import (
    Cadence,
    Cashflow,
    Comparison,
    Contribution,
    DoyajiError,
    Drawdown,
    PortfolioSpec,
    Position,
    PriceFrame,
    Rebalance,
    Result,
    RollingStats,
    SeriesPoint,
    Summary,
    Trade,
    schema_for,
)
from doyaji.strategy import Allocation, Context, Strategy, WeightFn, adapt, buy_and_hold

__version__ = "0.2.0"

__all__ = [
    "Account",
    "Allocation",
    "CacheEntry",
    "Cadence",
    "Cashflow",
    "Comparison",
    "Context",
    "Contribution",
    "DoyajiError",
    "Drawdown",
    "PortfolioSpec",
    "Position",
    "PriceFrame",
    "Provider",
    "Rebalance",
    "Result",
    "RollingStats",
    "SeriesPoint",
    "Strategy",
    "Summary",
    "Trade",
    "WeightFn",
    "__version__",
    "adapt",
    "buy_and_hold",
    "cache_status",
    "clear_cache",
    "compare",
    "default_cache_path",
    "load",
    "run",
    "schema_for",
    "summarize",
]
