"""Load knowledge profiles and retrieve passages from ChromaDB."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import chromadb

from src.config import CHROMA_DIR, PROFILES_DIR, RETRIEVAL_TOP_K

logger = logging.getLogger(__name__)


class KnowledgeBase:
    """Hybrid knowledge base: profiles (always loaded) + ChromaDB (query-time retrieval)."""

    def __init__(self):
        self._profiles: dict[str, str] = {}
        self._collection = None
        self._load_profiles()
        self._load_chroma()

    def _load_profiles(self):
        """Load pre-built researcher knowledge profiles."""
        for name in ("taniguchi", "hirai"):
            path = PROFILES_DIR / f"{name}.md"
            if path.exists():
                self._profiles[name] = path.read_text(encoding="utf-8")
                logger.info(f"Loaded profile: {name} ({len(self._profiles[name])} chars)")
            else:
                logger.warning(f"Profile not found: {path}. Run build_profiles.py first.")
                self._profiles[name] = ""

    def _load_chroma(self):
        """Load ChromaDB collection."""
        if not CHROMA_DIR.exists():
            logger.warning(f"ChromaDB not found: {CHROMA_DIR}. Run build_index.py first.")
            return
        try:
            client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            self._collection = client.get_collection("researcher_materials")
            logger.info(f"ChromaDB loaded: {self._collection.count()} chunks")
        except Exception as e:
            logger.warning(f"Failed to load ChromaDB: {e}")

    def get_profile(self, researcher: str) -> str:
        """Get the full knowledge profile for a researcher."""
        return self._profiles.get(researcher, "")

    def retrieve(
        self,
        query: str,
        researcher: Optional[str] = None,
        top_k: int = RETRIEVAL_TOP_K,
    ) -> list[dict]:
        """Retrieve relevant passages from ChromaDB.

        Args:
            query: Search query text.
            researcher: Filter to specific researcher ("taniguchi", "hirai", or None for all).
            top_k: Number of passages to return.

        Returns:
            List of dicts with 'text', 'source_file', 'section', 'researcher'.
        """
        if not self._collection:
            return []

        where_filter = None
        if researcher:
            where_filter = {
                "$or": [
                    {"researcher": researcher},
                    {"researcher": "shared"},
                ]
            }

        try:
            results = self._collection.query(
                query_texts=[query],
                n_results=top_k,
                where=where_filter,
            )
        except Exception as e:
            logger.error(f"ChromaDB query failed: {e}")
            return []

        passages = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i] if results["metadatas"] else {}
                passages.append({
                    "text": doc,
                    "source_file": meta.get("source_file", ""),
                    "section": meta.get("section", ""),
                    "researcher": meta.get("researcher", ""),
                })

        return passages

    def format_passages(self, passages: list[dict]) -> str:
        """Format retrieved passages for inclusion in prompts."""
        if not passages:
            return ""
        parts = []
        for p in passages:
            header = f"[{p['source_file']}"
            if p["section"]:
                header += f" — {p['section']}"
            header += "]"
            parts.append(f"{header}\n{p['text']}")
        return "\n\n---\n\n".join(parts)
