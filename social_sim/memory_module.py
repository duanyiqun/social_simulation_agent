from __future__ import annotations

"""Dynamic Memory Module with short-term buffer and long-term vector store.

Short-term memory keeps the last N messages. Long-term memory uses a FAISS
vector store with OpenAI embeddings for semantic retrieval.
"""

from dataclasses import dataclass
from typing import List, Dict, Any
from collections import deque
import os

try:
    # Prefer modern community package
    from langchain_community.vectorstores import FAISS  # type: ignore
except Exception:
    from langchain.vectorstores import FAISS  # type: ignore

from langchain_openai import OpenAIEmbeddings  # type: ignore

try:
    from langchain_core.documents import Document  # type: ignore
except Exception:
    from langchain.docstore.document import Document  # type: ignore
# We implement our own lightweight short-term buffer using deque for LC v1 compatibility.
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from .utils.config import MemoryConfig


@dataclass
class MemoryEntry:
    description: str
    timestamp: int
    importance_score: float
    embedding: List[float] | None = None
    meta: Dict[str, Any] | None = None


class MemoryModule:
    def __init__(self, short_term_window: int | None = None):
        self.cfg = MemoryConfig()
        self.short_term_window = short_term_window or self.cfg.short_term_window
        self.short_term: deque = deque(maxlen=self.short_term_window)
        self.embeddings = self._build_embeddings()
        self.faiss = None
        self.long_term_list: List[Dict[str, Any]] = []
        # If using real embeddings (API key available), initialize FAISS index
        if os.getenv("OPENAI_API_KEY", ""):
            try:
                self.faiss = FAISS.from_texts(["__seed__"], self.embeddings, metadatas=[{"seed": True}])
            except Exception:
                # Fallback: disable FAISS if init fails
                self.faiss = None

    def add_message(self, role: str, content: str) -> None:
        """Add a message to short-term memory and index to long-term.

        Role can be one of: "system", "user", "assistant".
        """
        if role == "system":
            msg = SystemMessage(content=content)
        elif role == "assistant":
            msg = AIMessage(content=content)
        else:
            msg = HumanMessage(content=content)
        self.short_term.append(msg)
        # Index in FAISS if available
        if self.faiss is not None:
            self.faiss.add_texts([content], metadatas=[{"role": role}])

    def add_entry(self, entry: MemoryEntry) -> None:
        """Add a structured memory entry to long-term store."""
        text = entry.description
        meta = {
            "timestamp": entry.timestamp,
            "importance": entry.importance_score,
            **(entry.meta or {}),
        }
        if self.faiss is not None:
            self.faiss.add_texts([text], metadatas=[meta])
        else:
            self.long_term_list.append({"content": text, "metadata": meta})

    def retrieve_memories(self, query: str, k: int | None = None) -> List[Dict[str, Any]]:
        """Retrieve top-k relevant memories via semantic similarity."""
        k = k or self.cfg.long_term_k
        if self.faiss is not None:
            docs = self.faiss.similarity_search(query, k=k)
            return [
                {"content": d.page_content, "metadata": d.metadata}
                for d in docs
            ]
        # Offline retrieval: naive scoring by substring match length
        scored = []
        for item in self.long_term_list:
            content = item["content"]
            score = 1.0 if query and (query.lower() in content.lower()) else 0.5
            scored.append((score, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [s[1] for s in scored[:k]]

    def get_short_term_window(self) -> List[Dict[str, Any]]:
        msgs = list(self.short_term)
        out = []
        for m in msgs:
            role = (
                "system" if isinstance(m, SystemMessage)
                else "assistant" if isinstance(m, AIMessage)
                else "user"
            )
            content = getattr(m, "content", "")
            out.append({"role": role, "content": content})
        return out

    def _build_embeddings(self):
        api_key = os.getenv("OPENAI_API_KEY", "")
        if api_key:
            return OpenAIEmbeddings()
        # Fallback dummy embeddings to allow offline runs
        class DummyEmbeddings:
            def __init__(self, dim: int = 384):
                self.dim = dim
            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                return [self._hash_vec(t) for t in texts]
            def embed_query(self, text: str) -> List[float]:
                return self._hash_vec(text)
            def _hash_vec(self, text: str) -> List[float]:
                h = abs(hash(text))
                # deterministic pseudo-vector
                return [((h >> (i % 32)) & 0xFF) / 255.0 for i in range(self.dim)]
        return DummyEmbeddings()

    def _embed_one(self, text: str) -> List[float]:
        # Use OpenAIEmbeddings or DummyEmbeddings depending on init
        if hasattr(self.embeddings, "embed_query"):
            return self.embeddings.embed_query(text)
        # DummyEmbeddings exposes embed_query as well; fallback:
        return self.embeddings.embed_query(text)