"""The RAG pipeline from llm-security-rag. Agents and the MCP server use search(); app.py and eval/ use pipeline.ask()."""
from src.rag.retrieve import Chunk, search

__all__ = ["Chunk", "search"]
