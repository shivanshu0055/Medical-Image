"""
MedBoard — rag/embedder.py
Phase 5: Knowledge Base Loader, CPU Embedder & Hybrid ChromaDB Vector Index

Design choices:
  - Embedding model (`all-MiniLM-L6-v2`) is explicitly pinned to CPU so the 4GB
    GPU VRAM remains free for ResNet-34 U-Net++ and EfficientNet-B0.
  - Persistent ChromaDB index lives in `rag/vector_store/` and is built offline
    via `scripts/build_vector_store.py` (or lazily if out of sync).
  - Hybrid reranking combines dense cosine similarity (0.70), exact clinical
    keyword/token overlap (0.20), and class-specificity tie-breaking (0.10),
    followed by category-diverse selection so retrieved snippets cover distinct
    clinical facets (e.g., imaging + differential/risk + workup).
  - Includes a deterministic keyword-overlap fallback when offline.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import yaml


def _load_rag_config(config_path: str = "configs/config.yaml") -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        path = Path(__file__).resolve().parent.parent / "configs" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg.get("rag", {})


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def load_knowledge_base(knowledge_base_path: str | Path) -> list[dict[str, Any]]:
    """Load and validate all JSON knowledge-base files from `knowledge_base_path`."""
    kb_dir = Path(knowledge_base_path)
    if not kb_dir.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: '{kb_dir}'")

    entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    required_keys = {"id", "tumor_type", "title", "source", "text"}

    for json_file in sorted(kb_dir.glob("*.json")):
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list in '{json_file}', got {type(data).__name__}")
        for item in data:
            missing = required_keys - set(item.keys())
            if missing:
                raise ValueError(f"KB entry in '{json_file}' missing keys: {sorted(missing)}")
            entry_id = str(item["id"])
            if entry_id in seen_ids:
                raise ValueError(f"Duplicate KB entry id '{entry_id}' in '{json_file}'")
            seen_ids.add(entry_id)

            raw_kw = item.get("keywords", [])
            keywords = [str(k).strip() for k in raw_kw] if isinstance(raw_kw, list) else []

            entries.append(
                {
                    "id": entry_id,
                    "tumor_type": str(item["tumor_type"]).lower(),
                    "category": str(item.get("category", "general")),
                    "title": str(item["title"]),
                    "source": str(item["source"]),
                    "guideline_org": str(item.get("guideline_org", "Clinical Ref")),
                    "pmcid": str(item.get("pmcid", "")),
                    "pmid": str(item.get("pmid", "")),
                    "doi": str(item.get("doi", "")),
                    "section": str(item.get("section", "")),
                    "url": str(item.get("url", "")),
                    "keywords": keywords,
                    "text": str(item["text"]),
                }
            )

    return entries


class KnowledgeBaseIndex:
    """Manages embedding, indexing, and hybrid querying of the MedBoard KB."""

    def __init__(self, config_path: str = "configs/config.yaml"):
        rag_cfg = _load_rag_config(config_path)
        self.kb_path = Path(rag_cfg.get("knowledge_base_path", "rag/knowledge_base"))
        self.vector_store_path = Path(rag_cfg.get("vector_store_path", "rag/vector_store"))
        self.embedding_model_name = rag_cfg.get(
            "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.top_k = int(rag_cfg.get("top_k", 3))
        self.collection_name = rag_cfg.get("collection_name", "medboard_knowledge")

        self._entries: Optional[list[dict[str, Any]]] = None
        self._embedder = None
        self._client = None
        self._collection = None
        self._fallback_mode = False

    def _get_entries(self) -> list[dict[str, Any]]:
        if self._entries is None:
            self._entries = load_knowledge_base(self.kb_path)
        return self._entries

    def _get_embedder(self):
        if self._embedder is None and not self._fallback_mode:
            from sentence_transformers import SentenceTransformer

            # Explicitly pin to CPU to preserve GPU VRAM for segmentation & classification
            try:
                self._embedder = SentenceTransformer(
                    self.embedding_model_name,
                    device="cpu",
                    local_files_only=True,
                )
            except Exception:
                self._embedder = SentenceTransformer(self.embedding_model_name, device="cpu")
        return self._embedder

    def _get_collection(self, force_rebuild: bool = False):
        import chromadb

        self.vector_store_path.mkdir(parents=True, exist_ok=True)
        if self._client is None:
            self._client = chromadb.PersistentClient(path=str(self.vector_store_path))

        if force_rebuild:
            try:
                self._client.delete_collection(name=self.collection_name)
            except Exception:
                pass
            self._collection = None

        if self._collection is None:
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def build_index(self, force_rebuild: bool = False) -> int:
        """
        Embed all knowledge-base entries on CPU and persist them in ChromaDB.
        Automatically refreshes if KB size changes. Returns indexed document count.
        """
        entries = self._get_entries()
        if not entries:
            return 0

        collection = self._get_collection(force_rebuild=force_rebuild)
        existing_count = collection.count()
        if not force_rebuild and existing_count == len(entries):
            return existing_count

        if existing_count != len(entries) and existing_count > 0:
            collection = self._get_collection(force_rebuild=True)

        embedder = self._get_embedder()
        documents = [
            f"{e['title']}. {e['text']} Keywords: {', '.join(e['keywords'])}"
            if e["keywords"]
            else f"{e['title']}. {e['text']}"
            for e in entries
        ]
        embeddings = embedder.encode(
            documents,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        collection.upsert(
            ids=[e["id"] for e in entries],
            documents=documents,
            embeddings=embeddings,
            metadatas=[
                {
                    "tumor_type": e["tumor_type"],
                    "category": e["category"],
                    "title": e["title"],
                    "source": e["source"],
                    "guideline_org": e["guideline_org"],
                    "pmcid": e.get("pmcid", ""),
                    "pmid": e.get("pmid", ""),
                    "doi": e.get("doi", ""),
                    "section": e.get("section", ""),
                    "url": e.get("url", ""),
                    "keywords_str": ", ".join(e["keywords"]),
                    "raw_text": e["text"],
                }
                for e in entries
            ],
        )
        return collection.count()

    @staticmethod
    def _select_with_diversity(
        scored_items: list[dict[str, Any]],
        top_k: int,
        diverse_categories: bool = True,
    ) -> list[dict[str, Any]]:
        """Select top_k items while preferring distinct clinical categories."""
        ranked = sorted(scored_items, key=lambda x: x["score"], reverse=True)
        if not diverse_categories or len(ranked) <= top_k:
            return ranked[:top_k]

        selected: list[dict[str, Any]] = []
        seen_categories: set[str] = set()
        used_ids: set[str] = set()

        for item in ranked:
            cat = item.get("category", "")
            if cat not in seen_categories:
                selected.append(item)
                seen_categories.add(cat)
                used_ids.add(item["id"])
                if len(selected) == top_k:
                    return selected

        for item in ranked:
            if item["id"] not in used_ids:
                selected.append(item)
                used_ids.add(item["id"])
                if len(selected) == top_k:
                    break

        return selected

    @staticmethod
    def _lexical_score(query_tokens: set[str], doc_text: str, keywords_str: str) -> float:
        if not query_tokens:
            return 0.0
        doc_tokens = _tokenize(doc_text)
        kw_tokens = _tokenize(keywords_str)
        # Keyword matches carry higher diagnostic specificity than general prose tokens
        kw_hits = len(query_tokens & kw_tokens)
        doc_hits = len(query_tokens & doc_tokens)
        weighted = (1.5 * kw_hits + 0.8 * doc_hits) / max(len(query_tokens), 1)
        return float(min(weighted, 1.0))

    def _keyword_fallback_query(
        self,
        query_text: str,
        tumor_type: Optional[str],
        top_k: int,
        diverse_categories: bool = True,
    ) -> list[dict[str, Any]]:
        """Deterministic token-overlap retrieval when embeddings are unavailable offline."""
        entries = self._get_entries()
        allowed_types = {tumor_type.lower(), "general"} if tumor_type else None
        candidates = [
            e for e in entries
            if allowed_types is None or e["tumor_type"] in allowed_types
        ]

        q_tokens = _tokenize(query_text)
        scored: list[dict[str, Any]] = []
        for entry in candidates:
            kw_str = ", ".join(entry.get("keywords", []))
            lex = self._lexical_score(q_tokens, f"{entry['title']} {entry['text']}", kw_str)
            class_bonus = 0.15 if tumor_type and entry["tumor_type"] == tumor_type.lower() else 0.0
            score = round(min(0.85 * lex + class_bonus, 1.0), 4)
            scored.append(
                {
                    "id": entry["id"],
                    "tumor_type": entry["tumor_type"],
                    "category": entry["category"],
                    "title": entry["title"],
                    "source": entry["source"],
                    "guideline_org": entry.get("guideline_org", "Clinical Ref"),
                    "pmcid": entry.get("pmcid", ""),
                    "pmid": entry.get("pmid", ""),
                    "doi": entry.get("doi", ""),
                    "section": entry.get("section", ""),
                    "url": entry.get("url", ""),
                    "text": entry["text"],
                    "score": score,
                    "retrieval_mode": "keyword_fallback",
                }
            )

        return self._select_with_diversity(scored, top_k=top_k, diverse_categories=diverse_categories)

    def query(
        self,
        query_text: str,
        tumor_type: Optional[str] = None,
        top_k: Optional[int] = None,
        diverse_categories: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Retrieve top-k relevant clinical evidence snippets using hybrid dense+lexical
        reranking and category-diverse selection.
        """
        k = int(top_k if top_k is not None else self.top_k)
        if k <= 0:
            return []

        try:
            collection = self._get_collection(force_rebuild=False)
            entries = self._get_entries()
            if collection.count() != len(entries):
                self.build_index(force_rebuild=False)
                collection = self._get_collection(force_rebuild=False)

            embedder = self._get_embedder()
            q_vec = embedder.encode(
                [query_text],
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()

            where_filter = (
                {"tumor_type": {"$in": [tumor_type.lower(), "general"]}}
                if tumor_type
                else None
            )

            # Pull a broader candidate pool so hybrid reranker + diversity can select best facets
            total_docs = collection.count()
            candidate_k = min(max(k * 8, 24), total_docs) if total_docs > 0 else k

            res = collection.query(
                query_embeddings=q_vec,
                n_results=candidate_k,
                where=where_filter,
                include=["metadatas", "distances"],
            )

            ids = (res.get("ids") or [[]])[0]
            metadatas = (res.get("metadatas") or [[]])[0]
            distances = (res.get("distances") or [[]])[0]

            q_tokens = _tokenize(query_text)
            candidates: list[dict[str, Any]] = []
            for doc_id, meta, dist in zip(ids, metadatas, distances):
                cosine_sim = max(0.0, min(1.0, 1.0 - float(dist)))
                raw_text = meta.get("raw_text", "")
                title = meta.get("title", "")
                kw_str = meta.get("keywords_str", "")
                lex_score = self._lexical_score(q_tokens, f"{title} {raw_text}", kw_str)

                entry_type = meta.get("tumor_type", "")
                class_bonus = 1.0 if (tumor_type and entry_type == tumor_type.lower()) else 0.0
                hybrid_score = round(
                    min(1.0, 0.70 * cosine_sim + 0.20 * lex_score + 0.10 * class_bonus),
                    4,
                )

                candidates.append(
                    {
                        "id": doc_id,
                        "tumor_type": entry_type,
                        "category": meta.get("category", ""),
                        "title": title,
                        "source": meta.get("source", ""),
                        "guideline_org": meta.get("guideline_org", "Clinical Ref"),
                        "pmcid": meta.get("pmcid", ""),
                        "pmid": meta.get("pmid", ""),
                        "doi": meta.get("doi", ""),
                        "section": meta.get("section", ""),
                        "url": meta.get("url", ""),
                        "text": raw_text,
                        "score": hybrid_score,
                        "retrieval_mode": "hybrid_chromadb",
                    }
                )

            return self._select_with_diversity(
                candidates,
                top_k=k,
                diverse_categories=diverse_categories,
            )

        except Exception:
            self._fallback_mode = True
            return self._keyword_fallback_query(
                query_text,
                tumor_type,
                k,
                diverse_categories=diverse_categories,
            )
