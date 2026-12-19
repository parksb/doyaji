# Engineering Guidelines

## Core Principles

1. **Do not reinvent the wheel**: Delegate standard concerns to battle-tested libraries (`numpy`, `msgspec`, `pyxirr`, `yfinance`, `cyclopts`, `rich`, stdlib `sqlite3`) and focus custom code on backtesting domain logic.
2. **Human readability and semantic spacing**: Write clear, uncluttered code with blank lines separating logical blocks.
3. **Top-down reading flow (Stepdown Rule)**: Place public entrypoints and high-level orchestration at the top of each file, followed by helpers ordered by execution flow.
4. **Deep modules**: Prefer a small number of cohesive modules with narrow public interfaces and deep internal implementations over many shallow wrappers.
5. **Compose small general-purpose functions**: Build domain-specific behavior by composing small, pure, reusable helpers.
6. **Minimal comments**: Avoid inline comments. Add at most a single-line docstring on public functions or classes only when genuinely helpful.
7. **English-only text**: Write all code, docstrings, comments, CLI help, output messages, errors, logs, and commit messages in English.
8. **Follow clig.dev**: CLI output is human-first yet machine-friendly (`--json`, TTY detection, `NO_COLOR`, `stdout` for data, `stderr` for progress/errors, exit codes `0`/`1`/`2`, clean `SIGINT`, XDG paths, non-interactive safety).
9. **Pythonic stdlib-style APIs**: Use concise standard-library-like names, `Protocol` duck typing, immutable value objects, natural dunder methods (`in`, `[]`, `len`), `datetime.date`, `pathlib.Path`, and keyword-only (`*`) optional parameters.

## Workflow & Verification

- Use **Conventional Commits** (`feat(core): ...`, `feat(cli): ...`, `fix(core): ...`, `refactor: ...`, `docs: ...`, `chore: ...`).
- Keep commits atomic and green. Run before every commit:

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```
