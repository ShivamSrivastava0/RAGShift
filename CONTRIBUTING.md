# Contributing

```bash
uv sync                      # Python 3.11+; installs the dev tools
uv run pytest                # the suite runs offline in seconds (toy corpus, hashing embedder)
uv run ruff check . && uv run ruff format --check .
```

Ground rules:

- **Measured numbers only.** Anything quoted in the README comes from a run you can
  reproduce with the command next to it. Misses are published, not hidden.
- **Determinism.** Results must not depend on corpus order, thread count or cache state.
  If you change chunking, embedding or ranking output, bump `CACHE_VERSION` in
  `ragshift/cache.py`.
- **Tests first for statistics.** Changes to `stats.py`, `verdict.py`, `attribution.py`
  or `shrink/` need a test that pins the behaviour (see `tests/`).
- Keep the core dependency-free beyond NumPy, Pydantic, PyYAML, Typer and Rich; model
  code goes behind the `models` extra.

Commit messages: imperative mood, one topic per commit (`Add int8 rescoring`, not
`updates`).
