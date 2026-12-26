import json
import math
import os
import subprocess
import sys
from collections.abc import Mapping
from datetime import date, timedelta
from pathlib import Path

from doyaji.data import load


class SeedProvider:
    def __init__(self, store: dict[str, dict[date, float]]) -> None:
        self.store = store

    def fetch(self, ticker: str, start: date, end: date) -> Mapping[date, float]:
        return {d: p for d, p in self.store.get(ticker, {}).items() if start <= d <= end}


def _seed_cache(cache_dir: Path) -> None:
    start = date(2020, 1, 2)
    days = 365 * 4 + 10
    dates = [start + timedelta(days=i) for i in range(days)]
    store = {
        "VOO": {d: 100.0 * (1.12 ** (i / 365.0)) for i, d in enumerate(dates)},
        "VGIT": {d: 50.0 * (1.03 ** (i / 365.0)) for i, d in enumerate(dates)},
        "SPY": {d: 300.0 * (1.12 ** (i / 365.0)) for i, d in enumerate(dates)},
    }
    load(
        ["VOO", "VGIT", "SPY"],
        dates[0],
        dates[-1],
        provider=SeedProvider(store),
        cache_path=cache_dir / "prices.db",
    )


def _run_cli(
    args: list[str], *, cache_dir: Path, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["DOYAJI_CACHE_DIR"] = str(cache_dir)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-m", "doyaji_cli", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_cli_run_and_compare_json_compact_offline(tmp_path: Path) -> None:
    _seed_cache(tmp_path)

    res = _run_cli(
        [
            "run",
            "VOO:60,VGIT:40",
            "--start",
            "2020-01-02",
            "--end",
            "2024-01-05",
            "--benchmark",
            "SPY",
            "--rolling",
            "1,3",
            "--offline",
            "--json",
        ],
        cache_dir=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    assert payload["series"] == []
    assert payload["trades"] == []
    assert "3y" in payload["summary"]["rolling"]
    assert len(res.stdout) < 5000

    cmp_res = _run_cli(
        [
            "compare",
            "60/40 Bal=VOO:60,VGIT:40",
            "eq=VOO:100",
            "--start",
            "2020-01-02",
            "--end",
            "2024-01-05",
            "--offline",
            "--json",
        ],
        cache_dir=tmp_path,
    )
    assert cmp_res.returncode == 0, cmp_res.stderr
    cmp_data = json.loads(cmp_res.stdout)
    assert [r["name"] for r in cmp_data["results"]] == ["60/40 Bal", "eq"]
    assert cmp_data["results"][1]["summary"]["cagr"] > cmp_data["results"][0]["summary"]["cagr"]


def test_cli_schema_init_and_toml_run(tmp_path: Path) -> None:
    _seed_cache(tmp_path)

    schema_res = _run_cli(["schema", "portfolio"], cache_dir=tmp_path)
    assert schema_res.returncode == 0
    schema_data = json.loads(schema_res.stdout)
    assert "properties" in schema_data or "$ref" in schema_data

    cfg_path = tmp_path / "demo.toml"
    init_res = _run_cli(["init", str(cfg_path), "--json"], cache_dir=tmp_path)
    assert init_res.returncode == 0
    assert cfg_path.is_file()

    dry_res = _run_cli(["run", str(cfg_path), "--dry-run", "--json"], cache_dir=tmp_path)
    assert dry_res.returncode == 0
    assert json.loads(dry_res.stdout)["valid"] is True

    run_res = _run_cli(
        [
            "run",
            str(cfg_path),
            "--start",
            "2020-01-02",
            "--end",
            "2023-12-29",
            "--offline",
            "--no-color",
        ],
        cache_dir=tmp_path,
    )
    assert run_res.returncode == 0, run_res.stderr
    assert "global_60_40" in run_res.stdout
    assert "\x1b[" not in run_res.stdout


def test_cli_structured_error_and_exit_codes(tmp_path: Path) -> None:
    bad_weights = _run_cli(["run", "VOO:0.8,VGIT:0.5", "--json"], cache_dir=tmp_path)
    assert bad_weights.returncode == 2
    err = json.loads(bad_weights.stderr)
    assert err["error"]["code"] == "WEIGHTS_EXCEED_ONE"
    assert "hint" in err["error"]

    miss = _run_cli(
        ["run", "VOO:100", "--start", "2020-01-02", "--end", "2021-01-02", "--offline", "--json"],
        cache_dir=tmp_path,
    )
    assert miss.returncode == 1
    assert json.loads(miss.stderr)["error"]["code"] == "CACHE_MISS"


def test_cli_cache_commands_and_import_hygiene(tmp_path: Path) -> None:
    _seed_cache(tmp_path)

    status = _run_cli(["cache", "status", "--json"], cache_dir=tmp_path)
    assert status.returncode == 0
    assert len(json.loads(status.stdout)) == 3

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "sys.argv = ['doyaji', 'run', 'VOO:60,VGIT:40', '--start', '2020-01-02', "
                "'--end', '2023-12-29', '--offline', '--json']; "
                "from doyaji_cli.main import main; main(); "
                "assert 'yfinance' not in sys.modules; "
                "assert 'pandas' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "DOYAJI_CACHE_DIR": str(tmp_path)},
        check=False,
    )
    assert probe.returncode == 0, probe.stderr

    cleared = _run_cli(["cache", "clear", "SPY", "--json"], cache_dir=tmp_path)
    assert cleared.returncode == 0
    assert json.loads(cleared.stdout)["deleted_rows"] > 0


def test_cli_compare_mixes_inline_and_python_function_strategy(tmp_path: Path) -> None:
    _seed_cache(tmp_path)

    strat_file = tmp_path / "momentum.py"
    strat_file.write_text(
        "def all_voo(ctx):\n    return {'VOO': 1.0} if len(ctx.history('VOO')) == 1 else None\n",
        encoding="utf-8",
    )

    res = _run_cli(
        [
            "compare",
            "bal=VOO:60,VGIT:40",
            f"custom={strat_file}:all_voo",
            "--tickers",
            "VOO,VGIT",
            "--start",
            "2020-01-02",
            "--end",
            "2023-12-29",
            "--offline",
            "--json",
        ],
        cache_dir=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert [r["name"] for r in data["results"]] == ["bal", "custom"]
    assert data["results"][1]["summary"]["cagr"] > data["results"][0]["summary"]["cagr"]


def test_cli_json_never_imports_optional_chart_libraries(tmp_path: Path) -> None:
    _seed_cache(tmp_path)

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "sys.argv = ['doyaji', 'run', 'VOO:60,VGIT:40', '--start', '2020-01-02', "
                "'--end', '2023-12-29', '--offline', '--json']; "
                "from doyaji_cli.main import main; main(); "
                "assert 'plotly' not in sys.modules; "
                "assert 'plotext' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "DOYAJI_CACHE_DIR": str(tmp_path)},
        check=False,
    )
    assert probe.returncode == 0, probe.stderr


def test_cli_html_and_plot_behavior(tmp_path: Path) -> None:
    _seed_cache(tmp_path)
    report_path = tmp_path / "report.html"

    res = _run_cli(
        [
            "run",
            "VOO:60,VGIT:40",
            "--start",
            "2020-01-02",
            "--end",
            "2023-12-29",
            "--benchmark",
            "SPY",
            "--rolling",
            "1,3",
            "--offline",
            "--html",
            str(report_path),
            "--json",
        ],
        cache_dir=tmp_path,
    )
    if res.returncode == 0:
        assert report_path.is_file()
        html_doc = report_path.read_text(encoding="utf-8")
        json_doc = json.loads(res.stdout)
        assert json_doc["series"] == []
        assert json_doc["execution"]["rebalance"] == "quarterly"
        assert "VOO" in json_doc["correlations"]
        for expected in (
            "Doyaji Backtest Tear-Sheet",
            "Key Performance Metrics",
            "EOY Returns",
            "Strategy Configuration",
            "Rolling Window Risk",
            "Monthly Returns",
            "Asset Daily Return Correlation Matrix",
            "Trades: On",
            "Log",
        ):
            assert expected in html_doc
    else:
        assert res.returncode == 1
        assert json.loads(res.stderr)["error"]["code"] == "MISSING_OPTIONAL_DEPENDENCY"


def test_cli_runs_composite_toml(tmp_path: Path) -> None:
    _seed_cache(tmp_path)
    comp_path = tmp_path / "multi.toml"
    comp_path.write_text(
        'name = "multi_account"\n'
        'rebalance = "none"\n\n'
        "[sleeves.core]\n"
        "weight = 0.7\n"
        'target = "VOO:60,VGIT:40"\n\n'
        "[sleeves.satellite]\n"
        "weight = 0.3\n"
        'target = "VOO:100"\n',
        encoding="utf-8",
    )

    res = _run_cli(
        [
            "run",
            str(comp_path),
            "--start",
            "2020-01-02",
            "--end",
            "2023-12-29",
            "--offline",
            "--json",
        ],
        cache_dir=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["name"] == "multi_account"
    assert data["final_equity"] > 100_000.0


def test_cli_sweep_ranks_allocations_offline(tmp_path: Path) -> None:
    _seed_cache(tmp_path)

    res = _run_cli(
        [
            "sweep",
            "VOO,VGIT",
            "--step",
            "20",
            "--sort",
            "cagr",
            "--top",
            "3",
            "--start",
            "2020-01-02",
            "--end",
            "2023-12-29",
            "--offline",
            "--json",
        ],
        cache_dir=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert len(data["results"]) == 3
    assert data["results"][0]["name"] == "VOO:100"


def test_cli_runs_all_repository_examples_offline(tmp_path: Path) -> None:
    examples_dir = Path(__file__).resolve().parents[3] / "examples"
    start = date(2020, 1, 2)
    days = 365 * 3 + 30
    dates = [start + timedelta(days=i) for i in range(days)]

    tickers = ("VTI", "TLT", "IEF", "GLD", "DBC", "SHY", "SPY", "VXUS", "BND", "EFA", "AGG", "IVV")
    store: dict[str, dict[date, float]] = {}
    for idx, ticker in enumerate(tickers):
        drift = 0.03 + 0.015 * (idx % 4)
        amp = 0.08 if ticker in {"SPY", "VTI", "EFA", "DBC"} else 0.03
        period = 45.0 + 13.0 * idx
        store[ticker] = {
            d: 100.0
            * ((1.0 + drift) ** (i / 365.0))
            * (1.0 + amp * math.sin(2.0 * math.pi * i / period))
            * (0.94 if (i % 97) in (0, 1) else 1.0)
            for i, d in enumerate(dates)
        }

    load(
        tickers,
        dates[0],
        dates[-1],
        provider=SeedProvider(store),
        cache_path=tmp_path / "prices.db",
    )

    cases: list[tuple[str, list[str]]] = [
        ("all_weather.toml", []),
        ("permanent_portfolio.toml", []),
        ("three_fund_dca.toml", []),
        ("core_satellite.toml", []),
        ("trend_filter.py:sma_200", ["--tickers", "SPY,IEF"]),
        ("trend_filter.py:golden_cross", ["--tickers", "SPY,IEF"]),
        ("dual_momentum.py:DualMomentum", []),
        ("inverse_volatility.py:InverseVolatility", []),
        ("rsi_mean_reversion.py:RsiMeanReversion", []),
        ("halloween.py:Halloween", ["--integer"]),
    ]

    for target, extra_args in cases:
        res = _run_cli(
            [
                "run",
                str(examples_dir / target),
                "--start",
                "2020-01-02",
                "--end",
                "2023-01-15",
                *extra_args,
                "--offline",
                "--json",
            ],
            cache_dir=tmp_path,
        )
        assert res.returncode == 0, f"{target} failed: {res.stderr}"
        payload = json.loads(res.stdout)
        assert payload["final_equity"] > 0.0, target
        assert payload["execution"]["trade_count"] > 0, target


def test_cli_html_report_uses_consistent_colors_sidebar_and_trade_markers(tmp_path: Path) -> None:
    _seed_cache(tmp_path)
    split_report = tmp_path / "split.html"
    wide_report = tmp_path / "wide.html"

    res_split = _run_cli(
        [
            "compare",
            "bal=VOO:60,VGIT:40",
            "spy=SPY:100",
            "--start",
            "2020-01-02",
            "--end",
            "2023-12-29",
            "--benchmark",
            "SPY",
            "--offline",
            "--html",
            str(split_report),
        ],
        cache_dir=tmp_path,
    )
    assert res_split.returncode == 0, res_split.stderr
    split_html = split_report.read_text(encoding="utf-8")
    assert '<div class="layout-split"' in split_html
    assert '<div class="side-primary">' in split_html
    assert "max-width:1520px" in split_html
    assert "Key Performance Metrics" in split_html
    assert "EOY Returns" in split_html
    assert "Cumulative Returns (%)" in split_html
    assert "Cumulative Returns (Volatility Matched)" in split_html
    assert "Rolling 3-Year CAGR (%)" in split_html
    assert "Upside Capture" in split_html
    assert "Downside Capture" in split_html
    assert "Risk vs. Return (Volatility vs. CAGR)" in split_html
    assert "Trades: On" in split_html
    assert "doyajiToggleStrategy" in split_html
    assert 'data-strategy-row="0"' in split_html
    assert "doyaji-sync-line" in split_html
    assert "doyaji-rolling-chart" in split_html
    assert 'data-strategy-idx="0"' in split_html
    assert "#2b6cb0" in split_html
    assert "#e0a100" in split_html
    assert "triangle-up" in split_html

    res_wide = _run_cli(
        [
            "compare",
            "a=VOO:100",
            "b=VOO:80,VGIT:20",
            "c=VOO:60,VGIT:40",
            "d=VOO:40,VGIT:60",
            "e=VOO:20,VGIT:80",
            "--start",
            "2020-01-02",
            "--end",
            "2023-12-29",
            "--offline",
            "--html",
            str(wide_report),
        ],
        cache_dir=tmp_path,
    )
    assert res_wide.returncode == 0, res_wide.stderr
    wide_html = wide_report.read_text(encoding="utf-8")
    assert "Performance Summary" in wide_html
    assert '<div class="layout-split"' not in wide_html
    assert "Trades: On" in wide_html


def test_cli_supports_execution_rf_cash_yield_and_warmup_flags(tmp_path: Path) -> None:
    _seed_cache(tmp_path)
    report_path = tmp_path / "quant_flags.html"

    res = _run_cli(
        [
            "compare",
            "bal=VOO:60,VGIT:40",
            "spy=SPY:100",
            "--start",
            "2020-02-03",
            "--end",
            "2023-12-29",
            "--benchmark",
            "SPY",
            "--execution",
            "next_close",
            "--rf",
            "4%",
            "--cash-yield",
            "rf",
            "--warmup",
            "5",
            "--offline",
            "--html",
            str(report_path),
            "--json",
        ],
        cache_dir=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    ex = payload["results"][0]["execution"]
    assert ex["execution"] == "next_close"
    assert ex["risk_free_rate"] == "4.00%"
    assert ex["cash_yield"] == "4.00%"
    assert ex["warmup_days"] == 5

    html_doc = report_path.read_text(encoding="utf-8")
    assert "RF: 4.00%" in html_doc
    assert "Next Close" in html_doc
    assert "Cash 4.00%" in html_doc
    assert "Warmup 5d" in html_doc


def test_cli_monthly_csv_offline_annualization_and_html_labels(tmp_path: Path) -> None:
    csv_dir = tmp_path / "monthly"
    csv_dir.mkdir()
    dates = [date(2015 + i // 12, (i % 12) + 1, 28) for i in range(61)]
    eq_lines = ["Date,Close"]
    bd_lines = ["Date,Close"]
    cpi_lines = ["observation_date,CPIAUCSL"]
    rf_lines = ["observation_date,TB3MS"]
    eq_val = 100.0
    bd_val = 100.0
    for i, d in enumerate(dates):
        if i > 0:
            eq_val *= 1.04 if i % 2 == 0 else 0.98
            bd_val *= 1.005 if i % 2 == 0 else 1.002
        eq_lines.append(f"{d.isoformat()},{eq_val:.4f}")
        bd_lines.append(f"{d.isoformat()},{bd_val:.4f}")
        cpi_lines.append(f"{d.replace(day=1).isoformat()},{200.0 + i * 0.5:.4f}")
        rf_lines.append(f"{d.replace(day=1).isoformat()},2.5")

    (csv_dir / "US_EQ.csv").write_text("\n".join(eq_lines) + "\n", encoding="utf-8")
    (csv_dir / "US_BD.csv").write_text("\n".join(bd_lines) + "\n", encoding="utf-8")
    (csv_dir / "FRED_CPIAUCSL.csv").write_text("\n".join(cpi_lines) + "\n", encoding="utf-8")
    (csv_dir / "FRED_TB3MS.csv").write_text("\n".join(rf_lines) + "\n", encoding="utf-8")

    report_path = tmp_path / "monthly.html"
    res = _run_cli(
        [
            "run",
            "US_EQ:60,US_BD:40",
            "--csv-dir",
            str(csv_dir),
            "--start",
            "2015-01-28",
            "--end",
            "2020-01-28",
            "--rf",
            "FRED:TB3MS",
            "--real",
            "--offline",
            "--html",
            str(report_path),
            "--json",
        ],
        cache_dir=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    assert payload["summary"]["bar_frequency"] == "monthly"
    assert payload["summary"]["volatility"] < 0.15
    assert not (tmp_path / "prices.db").exists()

    html_doc = report_path.read_text(encoding="utf-8")
    assert "Monthly VaR (95%)" in html_doc
    assert "Asset Monthly Return Correlation Matrix" in html_doc
    assert "Best Day" not in html_doc
    assert "Win Days" not in html_doc


def test_cli_multicurrency_asset_currency_and_calendar_flags(tmp_path: Path) -> None:
    csv_dir = tmp_path / "mixed"
    csv_dir.mkdir()
    (csv_dir / "IVV.csv").write_text(
        "Date,Close\n2024-01-02,100.0\n2024-01-03,105.0\n2024-01-04,110.0\n",
        encoding="utf-8",
    )
    (csv_dir / "MY_KR.csv").write_text(
        "Date,Close\n2024-01-02,10000.0\n2024-01-04,11000.0\n2024-01-05,11500.0\n",
        encoding="utf-8",
    )
    (csv_dir / "KRW=X.csv").write_text(
        "Date,Close\n2024-01-02,1300.0\n2024-01-03,1300.0\n2024-01-04,1430.0\n",
        encoding="utf-8",
    )

    res = _run_cli(
        [
            "run",
            "IVV:50,MY_KR:50",
            "--csv-dir",
            str(csv_dir),
            "--start",
            "2024-01-02",
            "--end",
            "2024-01-05",
            "--currency",
            "KRW",
            "--asset-currency",
            "MY_KR=KRW",
            "--calendar",
            "intersection",
            "--capital",
            "26000000",
            "--offline",
            "--json",
        ],
        cache_dir=tmp_path,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    assert payload["currency"] == "KRW"
    assert payload["initial_capital"] == 26_000_000.0
    assert payload["start"] == "2024-01-02"
    assert payload["end"] == "2024-01-04"
    expected_twrr = 0.5 * (1.10 * 1.10 - 1.0) + 0.5 * (1.10 - 1.0)
    assert abs(payload["summary"]["twrr"] - expected_twrr) < 1e-4


def test_cli_monthly_add_applies_to_python_and_composite_and_emits_terminal_warnings(
    tmp_path: Path,
) -> None:
    _seed_cache(tmp_path)
    strat_file = tmp_path / "hold.py"
    strat_file.write_text(
        "def hold_voo(ctx):\n"
        "    if len(ctx.history('VOO')) == 1:\n"
        "        return {'VOO': 1.0}\n"
        "    return None\n",
        encoding="utf-8",
    )
    comp_path = tmp_path / "comp.toml"
    comp_path.write_text(
        'name = "comp"\nrebalance = "none"\n\n[sleeves.core]\nweight = 1.0\ntarget = "VOO:100"\n',
        encoding="utf-8",
    )

    py_res = _run_cli(
        [
            "run",
            f"{strat_file}:hold_voo",
            "--tickers",
            "VOO",
            "--start",
            "2020-01-02",
            "--end",
            "2020-07-02",
            "--monthly-add",
            "1000",
            "--offline",
            "--json",
        ],
        cache_dir=tmp_path,
    )
    assert py_res.returncode == 0, py_res.stderr
    assert json.loads(py_res.stdout)["net_contributed"] > 100_000.0

    comp_res = _run_cli(
        [
            "run",
            str(comp_path),
            "--start",
            "2020-01-02",
            "--end",
            "2020-07-02",
            "--monthly-add",
            "1000",
            "--offline",
            "--json",
        ],
        cache_dir=tmp_path,
    )
    assert comp_res.returncode == 0, comp_res.stderr
    assert json.loads(comp_res.stdout)["net_contributed"] > 100_000.0

    warn_res = _run_cli(
        [
            "run",
            "VOO:100",
            "--start",
            "2020-01-02",
            "--end",
            "2020-06-02",
            "--warmup",
            "50",
            "--offline",
            "--no-color",
        ],
        cache_dir=tmp_path,
    )
    assert warn_res.returncode == 0
    assert "warning:" in warn_res.stderr
    assert "Insufficient warmup" in warn_res.stderr
