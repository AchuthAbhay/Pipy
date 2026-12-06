from langchain_ollama import ChatOllama

from minipi.config import MODEL_NAME, OLLAMA_HOST


def create_chat_model() -> ChatOllama:
    return ChatOllama(
        model=MODEL_NAME,
        base_url=OLLAMA_HOST,
        temperature=0,
    )
