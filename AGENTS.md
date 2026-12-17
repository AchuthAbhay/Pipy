# Working on pipy

- Python 3.11+, package in `src/pipy`, tests in `tests/` (pytest). Run `pytest`, `ruff check src tests` and `mypy src` before finishing.
- Tests must not need Ollama or API keys: use `tests/fakes.py::ScriptedChatModel` and the `workspace`/`isolated_home` fixtures.
- Tools raise `pipy.tools.ToolError` for expected failures; the agent turns any tool exception into an error `ToolMessage` for the model.
- Keep tool names, argument names and limits aligned with Pi's (`badlogic/pi-mono`, `packages/coding-agent/src/core/tools`).
- UIs only consume events from `pipy.core.events`; put shared behaviour in `core/runtime.py` or `modes/commands.py`, not in a single UI.

## Answering questions about the code

- Never describe what a file, function or module does from its name alone. Open it with `read` (or search it with `grep`) first. A directory listing shows names, not behaviour.
- To explain the project's structure, start with this one bash command. It prints the one-line docstring that opens nearly every file here (about 1,000 tokens): `grep -r -m1 -H '"""' --include='*.py' src tests`. Then `read` only the few files you need in more detail. Do not read many whole files: small models and free API tiers (e.g. Groq, 8,000 tokens per minute) reject large requests.
- Name only files, functions and commands you have seen. If you did not read something, say so instead of guessing.
- Several names here are misleading: `core/models.py` creates chat models per provider (it does not hold data classes), `core/resources.py` finds AGENTS.md files, skills and prompt templates, `modes/interactive.py` is the plain REPL and `modes/tui.py` the full-screen UI.
