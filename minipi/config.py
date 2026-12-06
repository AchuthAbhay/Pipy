
from pathlib import Path

MODEL_NAME = "mistral:latest"

OLLAMA_HOST = "http://localhost:11434"

# The directory from which MiniPi is launched.
WORKSPACE_ROOT = Path.cwd().resolve()

MAX_TOOL_ROUNDS = 5
