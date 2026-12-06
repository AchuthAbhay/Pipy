# MiniPi

MiniPi uses LangChain's Ollama integration and LangGraph to run a tool-calling
agent loop. Final responses stream to the terminal as tokens arrive. Install
and start Ollama, then ensure the configured model is available before
launching the CLI.

Install dependencies:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run MiniPi:

```powershell
.venv\Scripts\python.exe -m minipi.main
```

```text
minipi/
    __init__.py
    main.py
    config.py
    llm.py
    agent.py
    tools/
requirements.txt
```
