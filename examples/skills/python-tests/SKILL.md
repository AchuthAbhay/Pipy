---
name: python-tests
description: Write and run pytest tests for Python code. Use when adding features, fixing bugs, or when asked for tests.
---

# Python tests

1. Find the existing test layout with `find` (`tests/`, `test_*.py`) and read one test file to copy its style.
2. Write focused tests next to the existing ones. Prefer `tmp_path` and `monkeypatch` over real files and env vars.
3. Run `python -m pytest -q <file>` with bash and fix failures before reporting.
