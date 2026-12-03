"""
Trajectory-level semantic vector memory for Zenith.

Supports native ChromaDB PersistentClient when compatible with the host runtime
and seamlessly uses a persistent on-disk dense-embedding vector store
(./chroma_db/zenith_semantic_store.json) powered by Gemini embeddings with a
deterministic L2-normalized n-gram fallback.
"""
import hashlib
import json
import math
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from dotenv import load_dotenv

load_dotenv()


def _apply_pydantic_v1_shim() -> None:
    """Apply a best-effort compatibility shim for Pydantic v1 on Python 3.14+."""
    try:
        import pydantic.v1.fields as pv1_fields

        if getattr(pv1_fields.ModelField.prepare, "_zenith_patched", False):
            return

        orig_prepare = pv1_fields.ModelField.prepare

        def _patched_prepare(self):
            try:
                orig_prepare(self)
            except Exception:
                if self.type_ is pv1_fields.Undefined:
                    self.type_ = str
                    self.outer_type_ = str
                    self.required = False
                orig_prepare(self)

        _patched_prepare._zenith_patched = True  # type: ignore[attr-defined]
        pv1_fields.ModelField.prepare = _patched_prepare
    except Exception:
        pass


def _normalize_text(text: str) -> str:
    """Normalize text for deterministic matching and cache keys."""
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _local_ngram_embedding(text: str, dim: int = 256) -> List[float]:
    """Compute a deterministic L2-normalized character/word n-gram vector."""
    vec = np.zeros(dim, dtype=np.float32)
    normalized = _normalize_text(text)
    if not normalized:
        return vec.tolist()

    tokens = re.findall(r"[a-z0-9]+", normalized)
    features: List[str] = list(tokens)
    for token in tokens:
        if len(token) >= 3:
            for i in range(len(token) - 2):
                features.append(token[i : i + 3])
    for i in range(len(tokens) - 1):
        features.append(f"{tokens[i]}_{tokens[i + 1]}")

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec.tolist()


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


class ResearchMemory:
    """Persistent trajectory-level semantic cache for research queries and findings."""

    EMBEDDING_MODEL = "models/gemini-embedding-001"
    COLLECTION_NAME = "zenith_research_memory"

    def __init__(self, persist_dir: Optional[str] = None):
        """Initialize persistent vector storage with ChromaDB or disk vector fallback."""
        self.persist_dir = Path(
            persist_dir or os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
        )
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.store_path = self.persist_dir / "zenith_semantic_store.json"

        self.session_hits = 0
        self._lock = threading.RLock()
        self.session_misses = 0
        self._genai_client = None
        self._chroma_client = None
        self._chroma_collection = None
        self.backend_type = "Persistent Dense Vector Store (JSON + Gemini Embeddings)"
        self._entries: Dict[str, Dict[str, Any]] = {}

        self._init_genai_client()
        self._init_backend()

    def _init_genai_client(self) -> None:
        """Initialize Google GenAI client for dense embeddings if API key exists."""
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            return
        try:
            from google import genai

            self._genai_client = genai.Client(
                api_key=api_key,
                http_options={"timeout": 8000},
            )
        except Exception:
            self._genai_client = None

    def _init_backend(self) -> None:
        """Try ChromaDB PersistentClient first; fall back to JSON vector store."""
        _apply_pydantic_v1_shim()
        try:
            import chromadb

            self._chroma_client = chromadb.PersistentClient(
                path=str(self.persist_dir)
            )
            self._chroma_collection = self._chroma_client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
            self.backend_type = "ChromaDB PersistentClient"
        except Exception:
            self._chroma_client = None
            self._chroma_collection = None
            self.backend_type = "Persistent Vector Store (Gemini Embeddings)"

        self._load_disk_store()

    def _load_disk_store(self) -> None:
        """Load persisted semantic cache entries from disk."""
        if not self.store_path.exists():
            self._entries = {}
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._entries = raw
            else:
                self._entries = {}
        except Exception:
            self._entries = {}

    def _save_disk_store(self) -> None:
        """Persist semantic cache entries atomically to disk."""
        tmp_path = self.store_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(self._entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(self.store_path)

    def _embed_text(self, text: str) -> Dict[str, Any]:
        """Compute dense embedding via Gemini API (memoized) with n-gram fallback."""
        trimmed = (text or "").strip()[:4000]
        cache = self.__dict__.setdefault("_embed_cache", {})
        if trimmed in cache:
            return cache[trimmed]
        result = self._embed_text_uncached(trimmed)
        if len(cache) > 512:
            cache.clear()
        cache[trimmed] = result
        return result

    def _embed_text_uncached(self, text: str) -> Dict[str, Any]:
        trimmed = text
        if self._genai_client and trimmed:
            try:
                response = self._genai_client.models.embed_content(
                    model=self.EMBEDDING_MODEL,
                    contents=trimmed,
                )
                embeddings = getattr(response, "embeddings", None)
                if embeddings and len(embeddings) > 0:
                    values = list(embeddings[0].values)
                    if values:
                        return {
                            "vector": values,
                            "model": self.EMBEDDING_MODEL,
                        }
            except Exception:
                pass

        return {
            "vector": _local_ngram_embedding(trimmed),
            "model": "local-ngram-256",
        }

    def _entry_id(self, term: str) -> str:
        """Build deterministic ID for a normalized query term."""
        norm = _normalize_text(term)
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]

    def _score_entry(
        self,
        query_norm: str,
        query_vec: List[float],
        query_local_vec: List[float],
        entry: Dict[str, Any],
    ) -> float:
        """Calculate semantic similarity with exact-match shortcut and dimension guard."""
        entry_norm = _normalize_text(entry.get("term", ""))
        if entry_norm == query_norm and query_norm:
            return 1.0

        stored_vec = entry.get("embedding", [])
        if stored_vec and len(stored_vec) == len(query_vec):
            return _cosine_similarity(query_vec, stored_vec)

        # Dimension mismatch or legacy entry: compare deterministic local signatures
        entry_local = entry.get("local_embedding") or _local_ngram_embedding(
            entry.get("term", "")
        )
        return _cosine_similarity(query_local_vec, entry_local)

    def store_research(
        self,
        term: str,
        context: str,
        metadata: Optional[dict] = None,
        sources: Optional[list] = None,
    ) -> None:
        """Embed and persist research findings and sources for a term/query."""
        if not term or not term.strip():
            return

        clean_term = term.strip()
        meta = dict(metadata or {})
        meta["term"] = clean_term
        meta["timestamp"] = datetime.now(timezone.utc).isoformat()
        clean_sources = list(sources or [])

        embed_info = self._embed_text(clean_term)
        local_vec = _local_ngram_embedding(clean_term)
        doc_id = self._entry_id(clean_term)

        entry = {
            "id": doc_id,
            "term": clean_term,
            "normalized_term": _normalize_text(clean_term),
            "content": context,
            "metadata": meta,
            "sources": clean_sources,
            "embedding": embed_info["vector"],
            "embedding_model": embed_info["model"],
            "local_embedding": local_vec,
        }
        with self._lock:
            self._entries[doc_id] = entry
            self._save_disk_store()

        if self._chroma_collection is not None:
            try:
                chroma_meta = {
                    k: (v if isinstance(v, (str, int, float, bool)) else str(v))
                    for k, v in meta.items()
                }
                self._chroma_collection.upsert(
                    ids=[doc_id],
                    documents=[context],
                    embeddings=[embed_info["vector"]],
                    metadatas=[chroma_meta],
                )
            except Exception:
                pass

    def retrieve_research(
        self,
        term: str,
        n_results: int = 3,
        min_similarity: float = 0.78,
    ) -> List[dict]:
        """Retrieve semantically similar cached research entries ordered by similarity."""
        if not term or not self._entries:
            return []

        query_norm = _normalize_text(term)
        embed_info = self._embed_text(term.strip())
        query_vec = embed_info["vector"]
        query_local_vec = _local_ngram_embedding(term.strip())

        scored: List[Dict[str, Any]] = []
        for entry in self._entries.values():
            sim = self._score_entry(query_norm, query_vec, query_local_vec, entry)
            if sim >= min_similarity:
                scored.append(
                    {
                        "term": entry.get("term", ""),
                        "content": entry.get("content", ""),
                        "metadata": entry.get("metadata", {}),
                        "sources": entry.get("sources", []),
                        "similarity": round(float(sim), 4),
                        "embedding_model": entry.get("embedding_model", "unknown"),
                    }
                )

        scored.sort(key=lambda item: item["similarity"], reverse=True)
        return scored[:n_results]

    def has_researched(self, term: str, threshold: float = 0.82) -> bool:
        """Return True if term matches an exact or semantically close cached entry."""
        if not term or not self._entries:
            self.session_misses += 1
            return False

        query_norm = _normalize_text(term)
        for entry in self._entries.values():
            if entry.get("normalized_term") == query_norm:
                self.session_hits += 1
                return True

        matches = self.retrieve_research(
            term=term, n_results=1, min_similarity=threshold
        )
        if matches:
            self.session_hits += 1
            return True

        self.session_misses += 1
        return False

    def get_all_entries(self) -> List[Dict[str, Any]]:
        """Return lightweight view of all persisted cache entries for UI inspection."""
        items = []
        for entry in self._entries.values():
            meta = entry.get("metadata", {})
            items.append(
                {
                    "id": entry.get("id", ""),
                    "term": entry.get("term", ""),
                    "depth": meta.get("depth", 0),
                    "sources_count": len(entry.get("sources", [])),
                    "embedding_model": entry.get("embedding_model", "unknown"),
                    "timestamp": meta.get("timestamp", ""),
                    "content_preview": (entry.get("content", "")[:220] + "...")
                    if len(entry.get("content", "")) > 220
                    else entry.get("content", ""),
                }
            )
        items.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        return items

    def get_stats(self) -> Dict[str, Any]:
        """Return vector store diagnostics and hit/miss telemetry."""
        return {
            "total_entries": len(self._entries),
            "backend_type": self.backend_type,
            "persist_dir": str(self.persist_dir),
            "session_hits": self.session_hits,
            "session_misses": self.session_misses,
            "entries": self.get_all_entries(),
        }

    def clear_all(self) -> None:
        """Clear all cached entries from memory and persistent storage."""
        self._entries.clear()
        self.session_hits = 0
        self._lock = threading.RLock()
        self.session_misses = 0
        if self.store_path.exists():
            try:
                self.store_path.unlink()
            except Exception:
                pass
        if self._chroma_client is not None:
            try:
                self._chroma_client.delete_collection(self.COLLECTION_NAME)
                self._chroma_collection = self._chroma_client.get_or_create_collection(
                    name=self.COLLECTION_NAME,
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception:
                pass
