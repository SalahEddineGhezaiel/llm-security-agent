"""The agents' chat models (LangChain's ChatGroq). The old RAG pipeline keeps the groq SDK (src/rag/generate.py)."""
from langchain_groq import ChatGroq

from src.core.config import settings


def chat_model(name: str, temperature: float = 0) -> ChatGroq:
    """name: settings.fast_model or settings.llm_model. Retries cover rate limits, timeouts and server errors."""
    return ChatGroq(model=name, api_key=settings.groq_api_key, temperature=temperature,
                    reasoning_effort="low",  # gpt-oss: hidden reasoning tokens cost latency and budget
                    timeout=60, max_retries=2)
