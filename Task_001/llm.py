"""Фабрики LLM та embeddings через Ollama (можна підміняти провайдера в одному місці)."""
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from config import BASE_URL, EMBED_MODEL, MODEL


def get_llm(temperature: float = 0.0) -> ChatOllama | ChatOpenAI:
    if MODEL != 'qwen-8k':
        return ChatOpenAI(model=MODEL, base_url=BASE_URL, temperature=temperature)
    return ChatOllama(model=MODEL, base_url=BASE_URL, temperature=temperature, num_ctx=8192, reasoning=False)


def get_embeddings() -> OllamaEmbeddings | OpenAIEmbeddings:
    if MODEL != 'qwen-8k':
        return OpenAIEmbeddings(model=EMBED_MODEL, base_url=BASE_URL, check_embedding_ctx_length=False)
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=BASE_URL, num_gpu=0)
