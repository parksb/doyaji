# doyaji-cli

Scriptable backtesting CLI (`doyaji`) for portfolios and custom Python strategies, built on `doyaji-core`.

```bash
uv tool install "doyaji-cli[charts]"
doyaji run "VOO:60,VGIT:40" --start 2015-01-01 --benchmark SPY --rolling 3,5 --html report.html
```

See the main repository for full documentation: https://github.com/parksb/doyaji
