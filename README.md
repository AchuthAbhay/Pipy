# pipy

[![PyPI](https://img.shields.io/pypi/v/pipy-agent)](https://pypi.org/project/pipy-agent/)
[![CI](https://github.com/AchuthAbhay/Pipy/actions/workflows/ci.yml/badge.svg)](https://github.com/AchuthAbhay/Pipy/actions/workflows/ci.yml)

**A small, hackable coding agent for your terminal and browser, written in Python.**

pipy reads, edits and runs code in your project folder. It works with **local models** (Ollama,
LM Studio, llama.cpp, vLLM) and **cloud models** (Groq, OpenRouter, OpenAI, Anthropic and other
OpenAI-compatible APIs), and you can switch between them in the middle of a conversation.

It is a Python port of the core of [Pi](https://github.com/badlogic/pi-mono)'s coding agent, built
on [LangChain](https://python.langchain.com/) and [LangGraph](https://langchain-ai.github.io/langgraph/).

**In the terminal:** pick a provider and model, then chat with the agent and watch it read, edit
and run code.

![Demo: run pipy, pick Groq and a model on the start screen, then ask it to fix a bug. It reads todo.py, edits one line (shown as a red/green diff), runs pytest and explains the fix.](https://raw.githubusercontent.com/AchuthAbhay/Pipy/master/docs/images/demo.gif)

**In the browser** (`pipy --ui web`): a light editor with a file explorer, code editor and chat side
by side. The agent's edits open as diffs you can accept or reject change by change.

![pipy's web editor: file tree on the left, todo.py open with two proposed changes and Accept/Reject buttons, chat with tool calls on the right](https://raw.githubusercontent.com/AchuthAbhay/Pipy/master/docs/images/web-ui.png)

## Features

- **Seven tools**: `read`, `write`, `edit`, `bash`, `grep`, `find`, `ls`, with Pi's argument names
  and output limits (2,000 lines / 50 KB per result).
- **A light editor in your browser**: file explorer, code editor with syntax highlighting, and
  chat side by side. The agent's edits open as diffs you **accept or undo per change**, and you can
  send selected code to the chat with `Ctrl+L`.
- **Asks before risky actions**: deleting files, `git push`, `sudo`, inline code, uploads, reading
  secret files such as `.env` or `~/.ssh`, and writing outside the project folder. Allow once,
  always, or deny, in the terminal and in the browser.
- **Folder trust**: a cloned repo's `AGENTS.md`, `.pipy/settings.json`, `.env`, skills and prompts
  are ignored until you trust the folder.
- **Docker sandbox** (optional): shell commands run in a locked-down container that sees only the
  project folder, with no network, no API keys and secret files hidden.
- **Four interfaces**: the web editor, a terminal REPL, a full-screen terminal UI, and a
  print/JSON mode for scripts and pipes.
- **Any model**: local or cloud, chosen per run with `--model provider/model` or switched live with
  `/model`.
- **Sessions**: every chat is saved, so you can continue, resume, fork, rename or delete it. Long
  chats are summarised automatically when they near the model's context window.
- **Project context**: picks up `AGENTS.md` / `CLAUDE.md` rules, reusable **skills** (`SKILL.md`)
  and **prompt templates** (`/review`, `/name args`).
- **Token and cost tracking**: every run shows the tokens it used and what it cost (for example
  `3.2k in · 45 out · $0.0011`), and `/usage` totals the chat per model. Local models are free.
- **Logs**: each step is logged to the terminal with timings and token counts. Full tracebacks go
  to a log file.
- **No build step, few dependencies**: the web UI is one HTML file served by Python's standard library.

## Quick start

You need **Python 3.11+**. For local models, install [Ollama](https://ollama.com).

```bash
pip install "pipy-agent[all]"     # or: pipx install "pipy-agent[all]"
```

Or, to work on pipy itself, install it from a clone:

```bash
git clone https://github.com/AchuthAbhay/Pipy.git
cd Pipy
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS / Linux: source .venv/bin/activate
pip install -e ".[all]"
```

Then pick a model.

**Local (free, private, needs a decent GPU or patience):**

```bash
ollama pull qwen3:8b
pipy --model ollama/qwen3:8b
```

**Cloud (fast, free tier available), e.g. Groq:** get a key at
[console.groq.com](https://console.groq.com), then

```bash
# put your key in a .env file:  GROQ_API_KEY=gsk_...
#   ~/.pipy/agent/.env  for every project, or  .env  in the project folder
#   (a project .env is used once you trust that folder; pipy asks the first time)
#   (from a clone: cp .env.example .env)
pipy --model groq/openai/gpt-oss-120b
```

**Web UI:**

```bash
pipy --ui web                   # opens your browser
```

On Windows you can also double-click `run_pipy.bat` (terminal) or `run_pipy_web.bat` (browser).
Give `run_pipy_web.bat` a folder to work somewhere else: `run_pipy_web.bat D:\my\project`.

> **Tip:** small local models often ignore tools or stop early. Tool-calling models such as
> `qwen3:8b`, `qwen2.5-coder:7b` or larger work much better than the default `mistral:latest`.

## Using pipy

```bash
pipy                                         # pick a provider and model, then chat here
pipy --model groq/openai/gpt-oss-120b        # skip the picker and chat with this model
pipy -p "summarise README.md"                # answer once and exit
pipy @spec.md "implement this"               # attach files with @
git diff | pipy -p "review this diff"        # piped input is attached too
pipy --mode json "list the python files"     # JSONL event stream, for scripts
pipy -c                                      # continue the last session in this folder
pipy -r                                      # pick a session to resume
pipy --ui tui                                # full-screen terminal UI
pipy --tools read,grep,find,ls               # read-only agent
pipy --trust -p "run the tests"              # use this folder's AGENTS.md, .env... for this run
pipy --sandbox                               # run shell commands in a Docker container
```

### The start screen

Run `pipy` in a terminal and you first get a launcher: a gradient **PIPY** banner and the list of
providers, each marked ● ready (API key set, or local server running), ○ unavailable (with what's
missing), ★ favorite and ↺ last used, along with the model you used last. Press Enter on a provider
to see its live model list, and Enter again to start the chat.

![pipy's start screen: gradient PIPY banner above a list of providers with ready, unavailable, favorite and last-used markers](https://raw.githubusercontent.com/AchuthAbhay/Pipy/master/docs/images/terminal-start.png)

| Keys | |
|---|---|
| `↑ ↓` / `j k`, `1`…`0` | move, or open the 1st…10th item directly |
| `Enter`, `Esc` | open / start the chat, go back |
| `/` | search; in the model list you can also type any model id and press Enter |
| `f`, `s`, `v` | favorite, sort (ready, name, favorites, local), show ready providers only |
| `i`, `r`, `?`, `q` | endpoint and key details, check again, help, quit |

The launcher is skipped when you pass a model, a message, `-c`/`-r`/`--session`, `--no-launcher`, or
set `PIPY_NO_LAUNCHER=1`; `--launcher` forces it. Favorites and last choices are kept in
`~/.pipy/agent/launcher.json`. The chat itself shows the model, context use and folder above the
prompt, a spinner while the model thinks, coloured tool calls with red/green diffs for edits, and the
time and tool count after each answer.

Inside a chat, type `/help`. The commands:

| Command | What it does |
|---|---|
| `/model [provider/]name` | list models (recommended ones starred) or switch, e.g. `/model 1` or `/model groq/openai/gpt-oss-20b` |
| `/recommend` | models recommended for coding, and the key or `ollama pull` each needs |
| `/providers` | list providers, local or cloud, and whether their API keys are set |
| `/confirm [risky\|all\|off\|reset]` | show or change when pipy asks before risky actions (see *Safety*) |
| `/trust [yes\|no]` | show or change whether pipy uses this folder's project files (see *Safety*) |
| `/sandbox [on\|off]` | show or change whether shell commands run in a Docker container (see *Safety*) |
| `/new`, `/resume`, `/fork` | start, reopen or branch a session |
| `/compact [focus]` | summarise older messages to free up context |
| `/usage` (or `/cost`) | tokens used and estimated cost of this chat, per model (see *Tokens and cost*) |
| `/session`, `/name` | show session info, name the session |
| `/reload`, `/quit` | reload AGENTS.md / skills / templates, exit |
| `/skill:name`, `/template args` | run a skill or prompt template |

## Web editor

`pipy --ui web` starts a local server and opens a light, browser-based editor with the agent built in:

```text
┌──────────────┬──────────────────────────────────┬─────────────────────┐
│ Files  Chats │ calc.py ×  README.md ×           │ Chat                │
│ ▾ src        │  4  def average(xs):             │ > fix the bug       │
│   calc.py  M │  5 -    return sum/len + 1       │ ● read calc.py   ✓  │
│ ▸ tests      │  5 +    return sum/len  [Accept] │ ● edit calc.py   ✓  │
│              │                         [Reject] │ ● $ pytest       ✓  │
│ CHANGES (1)  │                                  │                     │
│ M calc.py ✓↺ │                                  │ [ Ask pipy…  ]      │
└──────────────┴──────────────────────────────────┴─────────────────────┘
```

- **Open any folder** with the folder button (`Ctrl+O`): browse your drives, or pick a recent
  folder. Chats, `AGENTS.md`, skills and tools switch to the new folder.
- **File explorer and editor**: tabs, syntax highlighting for Python, JavaScript/TypeScript, HTML,
  CSS, JSON, Markdown, C/C++, Java, Rust, Go, SQL, XML and YAML, find and replace (`Ctrl+F`), save
  (`Ctrl+S`). Line endings and BOMs are preserved, and a file changed on disk since you opened it
  is never silently overwritten.
- **Review the agent's edits**: every file pipy changes with `write` or `edit` opens as a diff with
  **Accept / Reject** on each change, plus *Accept all / Undo all*. The *Changes by pipy* list and
  `M`/`A` markers in the explorer show what is still waiting for review. Undo restores the exact
  original bytes, and deletes files the agent created. Changes made through `bash` are not tracked.
- **Ask about code**: select code and press `Ctrl+L` (or the *Ask pipy* button). The selection is
  attached to your next message with its file name and line numbers.
- **Chat**: streamed markdown replies, a card for every tool call, a model picker listing your
  Ollama models and every cloud provider whose key is set, chat history per folder (open, start,
  delete), a context meter, `/` completion and **Stop** (`Esc`).
- `Ctrl+J` hides the editor for a chat-only view, and you can drag the divider to resize the chat.

It only listens on `127.0.0.1`, and every request needs the random token in the link pipy prints
at start-up. That way other websites open in your browser cannot drive the agent. The editor's
file access is limited to the open folder (the agent's own tools are not). Options: `--port 8765`,
`--no-browser`. Stop takes effect between steps, so a running shell command finishes first.

## Models and providers

Prefix the model with its provider. Only the first segment names the provider, so model ids with
slashes work as they are (`groq/openai/gpt-oss-120b`).

| Provider | Runs | API key variable | Example |
|---|---|---|---|
| `ollama` (default) | local | none | `ollama/qwen3:8b` |
| `lmstudio`, `llamacpp`, `vllm` | local | none | `lmstudio/qwen2.5-coder-7b` |
| `groq` | cloud | `GROQ_API_KEY` | `groq/openai/gpt-oss-120b` |
| `openrouter` | cloud | `OPENROUTER_API_KEY` | `openrouter/qwen/qwen3-coder` |
| `together`, `deepseek`, `cerebras`, `fireworks`, `mistral` | cloud | `<NAME>_API_KEY` | `deepseek/deepseek-chat` |
| `openai` | cloud | `OPENAI_API_KEY` | `openai/gpt-4.1` |
| `anthropic` | cloud | `ANTHROPIC_API_KEY` | `anthropic/claude-sonnet-5-5` |
| `vertex` | cloud | `VERTEX_API_KEY` | `vertex/gemini-3.5-flash` |

**Google Vertex AI** uses a Vertex AI API key (express mode), with no Google Cloud project setup.
API keys cannot list models, so `/model` offers `gemini-3.5-flash`, `gemini-3.1-pro-preview`,
`gemini-3-flash-preview` and `gemini-2.5-flash`; any other Gemini model works as
`/model vertex/<id>`. If your Google project has other models, list them in `settings.json` with
`"models": {"vertex": ["gemini-3.5-flash", "..."]}`. Needs the `google` extra (included in `[all]`).

**Choosing a model.** An agent needs a model that calls tools reliably. pipy smooths over common
slips: it retries rejected tool calls, gives Gemini a simpler `edit` schema, runs tool calls that
local models write as text, and stops a model that repeats the same failing call. One test task
(read a file, fix a bug with `edit`, run the tests with `bash`, write a note) gave, in December 2026:

| Model | Result |
|---|---|
| `vertex/gemini-3.5-flash`, `gemini-3.1-pro-preview`, `gemini-3-flash-preview`, `gemini-2.5-flash` | completed |
| `groq/openai/gpt-oss-20b`, `groq/qwen/qwen3.8-27b` | completed |
| `groq/openai/gpt-oss-120b` | fixed the bug, but often skips the last step |
| `ollama/qwen2.5-coder:7b` | uses the tools, but gives up after a failed edit |
| `ollama/mistral` (7B) | describes the steps instead of calling tools |
| `ollama/phi3`, `ollama/llama2` | cannot call tools in Ollama (pipy says so) |

Small local models are fine for questions and small edits; for multi-step work use a cloud model or
a larger local one. The models that did best are starred as recommended for coding in `/model`, the
launcher and the web model picker. `/recommend` checks each against your own keys: ready, not
available to your key, key not set, or not installed in Ollama (with the `ollama pull` command).
Tested other models yourself? Replace the list with `"recommended"` in `settings.json`, either
`["groq/openai/gpt-oss-20b", "vertex/gemini-3.5-flash"]` or `{"groq/openai/gpt-oss-20b": "fast"}`.
If a model does not exist for your key (retired, or your account lacks access), pipy says so and
points to `/model`.

### Getting your API keys

pipy has no built-in keys: each person uses their own, and only for the providers they want.
Ollama needs no key at all. For a cloud model:

1. **Create a key** on the provider's site (you sign in with your own account):

   | Provider | Where | Variable |
   |---|---|---|
   | Groq (fast open models, free tier) | console.groq.com, API Keys | `GROQ_API_KEY` |
   | Google Vertex AI (Gemini) | Google Cloud console, Vertex AI express mode | `VERTEX_API_KEY` |
   | OpenRouter (many models, one key) | openrouter.ai, Keys | `OPENROUTER_API_KEY` |
   | Anthropic (Claude) | the Claude / Anthropic console, API keys | `ANTHROPIC_API_KEY` |
   | OpenAI | platform.openai.com, API keys | `OPENAI_API_KEY` |

2. **Put it in a `.env` file**, one `NAME=value` per line, for example `GROQ_API_KEY=gsk_...`.
   Use `~/.pipy/agent/.env` (on Windows `C:\Users\<you>\.pipy\agent\.env`) for every project,
   or `.env` in one project folder. `.env.example` lists every variable.
3. **Start pipy.** The provider now shows as ready on the start screen, in `/model`, `/providers`
   and the web model picker, with the models your key can use.

If a provider still shows "not set":

- The file must be named exactly `.env`. Windows Notepad often saves `.env.txt`; turn on file
  name extensions in Explorer to check.
- pipy reads `.env` when it starts: quit and start it again after changing a key (for the web UI,
  restart the server).
- A `.env` in a project folder is used only once you trust that folder (pipy asks the first time).
  This stops a downloaded project from supplying its own keys or settings. `~/.pipy/agent/.env`
  needs no trust.
- A variable already set in your shell wins over `.env` (and a project `.env` wins over the
  global one). Remove an old one with `Remove-Item Env:GROQ_API_KEY` (PowerShell) or
  `unset GROQ_API_KEY`.

`.env` is git-ignored, so keys are not committed.

**Your own server:** any OpenAI-compatible endpoint can be added under `providers` in
`settings.json`:

```json
{
  "providers": {
    "my-server": { "baseUrl": "http://192.168.1.20:8000/v1", "apiKeyEnv": null, "local": true }
  }
}
```

**Free tiers have limits.** Groq's free tier allows about 8,000 tokens per minute, and a request
that reads several large files can exceed it. pipy then says so. Start a new session, `/compact`,
or switch model.

## Configuration

Settings are merged in this order: built-in defaults, `~/.pipy/agent/settings.json`,
`./.pipy/settings.json`, environment variables, then command-line flags. See
[`examples/settings.json`](https://github.com/AchuthAbhay/Pipy/blob/master/examples/settings.json).

| Key | Default | Meaning |
|---|---|---|
| `defaultProvider` / `defaultModel` | `ollama` / `mistral:latest` | the model used at start-up (`/model` saves your choice here) |
| `providers` | built-in presets | per-provider `baseUrl`, `apiKeyEnv`, `local` |
| `baseUrl` | provider default | endpoint for `ollama`, `openai` or `anthropic` |
| `contextWindow` | the model's | when to auto-compact. Default: the model's own window, up to 200K (Gemini, Claude, GPT, Groq's `gpt-oss` and `qwen3`), else `32768`. Also Ollama's `num_ctx`, which stays `32768` unless set, as it decides how much memory the model uses |
| `defaultTools` | `["read","bash","edit","write"]` | plain names replace the list, `+x` / `-x` modify it |
| `maxTurns` | `50` | model turns per prompt |
| `restrictToWorkspace` | `false` | file tools refuse paths outside the folder (see *Safety*) |
| `confirmCommands` | `"risky"` | ask before risky actions: `"risky"`, `"all"` (every shell command too) or `"off"` (see *Safety*) |
| `bashTimeout` | `600` | seconds before a shell command is stopped, unless the model asks for another limit; `0` = none |
| `sandbox` | `false` | run shell commands in Docker: `true`, or `{enabled, image: "python:3.12-slim", network: "none", memory: "2g", cpus: 2}`; `network` is `"none"` or `"bridge"` (see *Safety*) |
| `compaction` | `{enabled, reserveTokens: 16384, keepRecentTokens: 20000}` | auto-compaction |
| `systemPrompt` / `appendSystemPrompt` | none | replace or extend the system prompt |
| `models` | asked from each provider | model ids to offer per provider instead, e.g. `{"vertex": ["gemini-3.5-flash"]}` (Vertex API keys cannot list models) |
| `recommended` | pipy's tested list | your models recommended for coding: `["groq/openai/gpt-oss-20b"]` or `{"groq/openai/gpt-oss-20b": "why"}` |
| `pricing` | built-in prices | model prices in US dollars per million tokens, e.g. `{"groq/llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79, "cachedInput": 0.3}}` (see *Tokens and cost*) |

Environment variables: `PIPY_PROVIDER`, `PIPY_MODEL`, `PIPY_BASE_URL`, `OLLAMA_HOST`,
`PIPY_LOG_LEVEL`, `PIPY_AGENT_DIR`.

**Project context and extensions**

Everything from the project folder below (rules, settings, `.env`, skills, prompt templates) is only
used once you trust the folder; files in `~/.pipy/agent/` are always used. See *Safety*.

| What | Where |
|---|---|
| Rules for the agent | `AGENTS.md` or `CLAUDE.md` in the project (and its parent folders), plus `~/.pipy/agent/AGENTS.md` for every project |
| Project settings and keys | `./.pipy/settings.json` and `./.env` (global: `~/.pipy/agent/settings.json` and `~/.pipy/agent/.env`) |
| Skills | `./.pipy/skills/<name>/SKILL.md` or `~/.pipy/agent/skills/` (see [`examples/skills`](https://github.com/AchuthAbhay/Pipy/tree/master/examples/skills)) |
| Prompt templates | `./.pipy/prompts/*.md` or `~/.pipy/agent/prompts/` (see [`examples/prompts`](https://github.com/AchuthAbhay/Pipy/tree/master/examples/prompts)) |
| Saved sessions | `~/.pipy/agent/sessions/` |

## Logs

pipy logs each step to the terminal it runs in and to `~/.pipy/agent/logs/pipy.log`:

```text
22:58:52 INFO     ▶ Run started  groq/openai/gpt-oss-120b  'Fix calc.py and rerun it to confirm.'
22:58:53 INFO       turn 1: model replied in 0.6s (1 tool call, 922 in / 43 out tokens)
22:58:53 INFO         ✓ bash: python check_calc.py  (0.1s, 282 chars)
22:58:56 INFO     ■ Run finished  (6 turns, 5 tool calls, 6.9k in · 357 out · $0.0025, 3.5s)
22:58:56 ERROR    ✖ Run failed after 0.0s: OpenAIModelNotFoundError: ... (traceback in ...pipy.log)
```

By default the terminal shows INFO with `--ui web`, only warnings and errors in the REPL and print
modes, and nothing in the full-screen UI. Change it with `--log-level debug|info|warning|error|off`.
The log file always records everything, including tracebacks. API keys are never logged, and
prompts appear only as short previews.

## Tokens and cost

pipy counts the tokens of every model call, as reported by the provider, and prices them:

- **after each run**: the terminal prints `✓ 2.5s · 1 tool call · 3.2k in · 45 out · $0.0011 · session
  $0.0154`, and the web UI shows the same line under the reply;
- **for the whole chat**: the web UI's header shows the chat's cost (click it for details), and
  `/usage` lists tokens and cost per model. Totals are saved with the chat, so they survive restarts
  and model switches, and include compaction summaries;
- **in scripts**: `--mode json` emits a `usage` event before `agent_end`, and the log has each run's
  total.

Prices come from a built-in table of Groq, OpenAI and Anthropic models
([`core/pricing.py`](https://github.com/AchuthAbhay/Pipy/blob/master/src/pipy/core/pricing.py), dated),
including cheaper cached input and long-prompt prices where the provider has them. Local models
(Ollama, LM Studio, llama.cpp, vLLM, and providers with `"local": true`) are free. For a model with no
known price (Groq's Llama models list none, for example) the tokens are still counted and the cost
shows as *unknown* until you add the price under `"pricing"` in settings.json. Prices change: treat
the numbers as estimates, and your provider's bill as the truth.

## Safety

pipy runs shell commands and edits files on your machine, with your permissions. It has three
layers of guardrails that are always on, and an optional Docker sandbox. The guardrails protect
against accidents and casual misuse; **only the sandbox isolates commands from your computer.**

**1. It asks before risky actions.** You can answer **yes** (once), **always** (this kind of action
until pipy exits) or **no**. If you say no, nothing happens and the model is told not to work around
it. Stopping a run while it waits counts as no. pipy asks before:

- shell commands that delete files (`rm`, `del`, `Remove-Item`, `find -delete`), throw away git work
  (`git reset --hard`, `git clean`, `git checkout --`, deleting branches, rewriting history), `git
  push`, `sudo`, permission changes, killing programs, uninstalling, publishing (`npm publish`, `gh pr
  merge`...), disk tools and shutdown;
- **inline code** (`python -c`, `node -e`, `perl -e`...), which pipy cannot check;
- **uploads**: `curl` or `wget` sending data, `scp`, `rsync` to another machine, `nc`;
- running downloaded code (`curl ... | bash`);
- **secret files**: reading, searching or changing `.env`, `~/.ssh`, `~/.aws`, `*.pem`, `*.key`,
  `.netrc`, `.npmrc` and similar, with any tool or command. What pipy reads is sent to the model
  provider. Searching a whole folder skips these files;
- **writing outside the project folder** with the `write` or `edit` tools.

It also looks inside `bash -c "..."`, `(...)` and `a && b`. Choose how careful it is with
`--confirm risky|all|off`, `"confirmCommands"` in settings.json, or `/confirm` during a chat
(`/confirm reset` forgets your "always" answers). With `-p` / JSON mode nobody can answer, so these
actions are refused (use `--confirm off` in scripts you trust).

**2. Project files need your trust.** A repository you clone can contain an `AGENTS.md` (instructions
the model follows), a `.pipy/settings.json` (which could turn approvals off, send your API key to
another server through a provider's `baseUrl`, or choose the shell), a `.env` (environment variables
for pipy and every command), and skills and prompt templates. The first time you start pipy in such
a folder, it lists these files and asks whether to trust the folder: **yes** (remember it, including
the folders inside), **only this time**, or **no** (pipy still works and ignores the files). The web
UI shows the same choice as a banner. Change it later with `/trust yes` or `/trust no`; trusted
folders are listed in `~/.pipy/agent/trusted-folders.json`. In `-p` / JSON mode pipy never asks: it
ignores the files and says so, and `--trust` uses them for one run.

**3. Commands have a time limit.** A shell command is stopped after 10 minutes unless the model asks
for another limit (`bashTimeout` in settings; `0` turns it off).

**4. Optional: run commands in a Docker sandbox.** The checks above read a command before it runs,
so they cannot see what a script or a test does once it runs. The sandbox handles that: with
`--sandbox`, `"sandbox": true` in settings.json, `/sandbox on`, or the *Sandbox* button in the web
UI, every `bash` command runs in a Docker container instead of on your computer:

- it sees **only the project folder** (at `/workspace`); your home folder, `~/.ssh` and other
  projects are not there;
- **secret files in the project** (`.env`, `*.pem`, `.ssh/`...) look empty and cannot be written;
- it gets **none of your environment variables**, so no API keys;
- **no network** by default (`"network": "bridge"` turns it on, e.g. to `pip install`);
- no Linux capabilities, no privilege escalation, and limits on memory, CPU and processes;
- one container per session, so packages installed by one command are there for the next; it is
  removed when pipy exits (and stops by itself after 12 hours if pipy is killed).

If Docker is not running, pipy says so and runs no commands; it never falls back to your computer
quietly. Settings are checked before they reach Docker, so a project's settings cannot add flags
such as `--privileged`. The `read`, `write` and `edit` tools still work on your files directly,
inside the project folder and with the checks above. The default image is `python:3.12-slim`; set
`"image"` to any image with the tools your project needs.

**What it does not protect against:**

- Without the sandbox, a command can always hide what it does, for example inside a script file
  the agent wrote, or a test that runs code. Shell redirections such as `echo > file.py` are not
  checked either.
- With the sandbox, commands can still change or delete files **in the project folder**, since it
  is mounted read-write. Use git, and review the changes.
- Prompt injection: text the model reads (a web page, a README, test output) can try to steer it.
  The checks above limit the damage, but only a careful model and your review stop it.
- `restrictToWorkspace` only limits the file tools; without the sandbox, **`bash` can still reach
  any path.** For an agent that cannot change anything, use `--tools read,grep,find,ls`.
- With `--confirm off` nothing is checked.

Run pipy in folders you trust, and review what it changes (the web UI shows every diff). Use the
sandbox for code you did not write.

## How it works

```text
cli.py ──► AgentSession (core/runtime.py) ──► Agent (core/agent.py, a LangGraph graph)
             │  settings, session file,          model ──(tool calls?)──► tools ──┐
             │  AGENTS.md / skills / templates     ▲                              │
             │                                     └──────────────────────────────┘
             └─► events (core/events.py) ──► REPL · TUI · web UI · print/JSON
```

The model decides which tools to call. Results go back to the model, and the loop ends when it
answers without tool calls (or after `maxTurns`). Every UI renders the same event stream.

```text
src/pipy/
  cli.py              command-line entry point, picks a mode
  config.py           paths (~/.pipy/agent, ./.pipy) and constants
  log.py              terminal + file logging
  core/
    agent.py          LangGraph agent loop and tool execution
    runtime.py        AgentSession: settings + session + resources + model + agent
    models.py         chat-model factory for every provider, model listing
    session.py        JSONL session files (tree of entries, fork, delete)
    compaction.py     summarise older messages near the context limit
    resources.py      AGENTS.md / CLAUDE.md, skills, prompt templates
    settings.py       layered settings
    system_prompt.py  builds the system prompt
    events.py         event types shared by every UI
    messages.py       message helpers (repair after interrupts, token estimates)
    dotenv.py         .env loader
    changes.py        originals of files the agent edits, for review / undo
    approval.py       which actions are risky (commands, secret files, outside writes), and waiting for the answer
    trust.py          trusted folders, and the project files that need trust
    sandbox.py        Docker sandbox for shell commands
    pricing.py        model prices, and token and cost totals
  tools/              read, write, edit, bash, grep, find, ls (+ truncation, path helpers)
  modes/              launcher.py (start screen), REPL, full-screen TUI, print/JSON, slash commands,
                      style.py (banner, colours), keys.py (key presses), and the web editor:
                      web.py (server), web_files.py (files, folders, review), web_assets/ (page, app.js,
                      bundled CodeMirror)
tests/                pytest suite with a scripted fake model (no network, no API keys)
examples/             sample settings.json, prompt template and skill
```

### Compared with Pi

| Pi (TypeScript) | pipy (Python) |
|---|---|
| agent loop (`packages/agent`) | `core/agent.py`: LangGraph `StateGraph` |
| tools `read, write, edit, bash, grep, find, ls` | `tools/*.py`: same names, argument schemas and limits |
| system prompt, `AGENTS.md`, skills, prompt templates | `core/system_prompt.py`, `core/resources.py` |
| JSONL session tree, compaction | `core/session.py`, `core/compaction.py` |
| layered `settings.json` | `core/settings.py` |
| interactive / print / JSON modes, slash commands | `modes/` (plus a web UI) |

Not ported yet: extensions/plugins, MCP, OAuth `/login`, RPC mode, HTML export and `/share`,
themes, images in `read`, project-trust prompts, message queues and `/tree` navigation (branching
works through `/fork`). Session files use LangChain's message format, so they are not
interchangeable with Pi's.

## Development

```bash
pip install -e ".[dev]"
pytest                  # 298 tests, no network, Ollama or API keys needed
ruff check .
mypy src                # also: mypy --platform win32 src, mypy --platform darwin src
```

GitHub Actions ([`.github/workflows/ci.yml`](https://github.com/AchuthAbhay/Pipy/blob/master/.github/workflows/ci.yml)) runs on every push to
`master` and every pull request: ruff, mypy for the Linux, Windows and macOS code paths, a syntax
check of the web UI script, the tests on Linux (Python 3.11, 3.12, 3.13), Windows and macOS, and a
package build that installs the wheel and runs `pipy --version`.

Tests use `tests/fakes.py::ScriptedChatModel`, a fake model that returns scripted replies.

The editor is [CodeMirror 6](https://codemirror.net/) (MIT), prebuilt into
`src/pipy/modes/web_assets/codemirror.js` so pipy needs no Node.js. To update it or add languages,
edit `scripts/build-codemirror/entry.js` and run `npm ci && npm run build` in that folder. Notes
for contributors (and for coding agents working on pipy) are in [`AGENTS.md`](https://github.com/AchuthAbhay/Pipy/blob/master/AGENTS.md).

pipy grew out of **minipi**, an earlier experiment in this repository with a fixed tool router. Its
code is in the git history.

## License

MIT; see [`LICENSE`](https://github.com/AchuthAbhay/Pipy/blob/master/LICENSE). pipy is an independent port and is not affiliated with Pi or
its authors.
