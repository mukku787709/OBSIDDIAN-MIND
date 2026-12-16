"""Graph-augmented Hybrid Retriever combining Chroma dense vectors, BM25, and Obsidian wikilinks."""

from __future__ import annotations

import re

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field
from rank_bm25 import BM25Okapi

from obsidian_mind.indexer import VaultIndexer

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _WORD_RE.findall(text)]


class GraphAugmentedRetriever(BaseRetriever):
    """LangChain BaseRetriever fusing dense vector similarity, BM25, and NetworkX graph hops."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    indexer: VaultIndexer
    top_k: int = Field(default=5)
    graph_hops: int = Field(default=1)
    hybrid_alpha: float = Field(default=0.65)
    tag_filter: str | None = Field(default=None)
    folder_filter: str | None = Field(default=None)

    def _matches_filters(self, doc: Document) -> bool:
        if self.tag_filter:
            raw_tags = str(doc.metadata.get("tags", ""))
            tag_list = [t.strip().lower() for t in raw_tags.split(",") if t.strip()]
            wanted = self.tag_filter.lstrip("#").lower()
            if not any(t == wanted or t.startswith(f"{wanted}/") for t in tag_list):
                return False
        if self.folder_filter:
            folder = str(doc.metadata.get("folder", "")).lower()
            if not folder.startswith(self.folder_filter.strip("/").lower()):
                return False
        return True

    def _bm25_search(self, query: str, candidate_docs: list[Document], limit: int) -> list[Document]:
        if not candidate_docs:
            return []
        corpus = [_tokenize(doc.page_content) for doc in candidate_docs]
        bm25 = BM25Okapi(corpus)
        scores = bm25.get_scores(_tokenize(query))
        ranked = sorted(
            zip(candidate_docs, scores, strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [doc for doc, score in ranked[:limit] if score > 0]

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
    ) -> list[Document]:
        self.indexer.ensure_loaded()
        all_docs = [d for d in self.indexer.documents if self._matches_filters(d)]
        if not all_docs:
            return []

        fetch_k = min(max(self.top_k * 3, 10), len(all_docs))

        # 1. Dense semantic search via ChromaDB
        dense_results = self.indexer.vector_store.similarity_search_with_score(query, k=fetch_k)
        dense_docs = [doc for doc, _ in dense_results if self._matches_filters(doc)]

        # 2. Lexical search via BM25
        bm25_docs = self._bm25_search(query, all_docs, limit=fetch_k)

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_k = 60.0
        scores_by_id: dict[str, float] = {}
        doc_by_id: dict[str, Document] = {}

        for rank, doc in enumerate(dense_docs, start=1):
            cid = str(doc.metadata.get("chunk_id", doc.page_content[:40]))
            doc_by_id[cid] = doc
            scores_by_id[cid] = scores_by_id.get(cid, 0.0) + self.hybrid_alpha * (1.0 / (rrf_k + rank))

        for rank, doc in enumerate(bm25_docs, start=1):
            cid = str(doc.metadata.get("chunk_id", doc.page_content[:40]))
            doc_by_id[cid] = doc
            scores_by_id[cid] = scores_by_id.get(cid, 0.0) + (1.0 - self.hybrid_alpha) * (
                1.0 / (rrf_k + rank)
            )

        ranked_ids = sorted(scores_by_id.keys(), key=lambda k: scores_by_id[k], reverse=True)
        primary_docs: list[Document] = []
        seen_ids: set[str] = set()
        seed_note_keys: list[str] = []

        for cid in ranked_ids[: self.top_k]:
            doc = doc_by_id[cid]
            enriched = Document(
                page_content=doc.page_content,
                metadata={
                    **doc.metadata,
                    "retrieval_score": round(scores_by_id[cid], 5),
                    "via_graph": False,
                },
            )
            primary_docs.append(enriched)
            seen_ids.add(cid)
            nk = str(doc.metadata.get("note_key", ""))
            if nk and nk not in seed_note_keys:
                seed_note_keys.append(nk)

        # 4. Graph-Augmented Expansion: bring in 1st chunk of linked neighbor notes
        if self.graph_hops <= 0 or not seed_note_keys:
            return primary_docs

        neighbor_keys: list[str] = []
        for seed in seed_note_keys[:3]:
            for nbr in self.indexer.graph.get_neighbors(seed, hops=self.graph_hops):
                nkey = nbr["note_key"]
                if nkey not in seed_note_keys and nkey not in neighbor_keys:
                    neighbor_keys.append(nkey)

        graph_docs: list[Document] = []
        docs_by_note: dict[str, list[Document]] = {}
        for doc in all_docs:
            docs_by_note.setdefault(str(doc.metadata.get("note_key", "")), []).append(doc)

        for nkey in neighbor_keys[:3]:
            candidates = docs_by_note.get(nkey, [])
            if not candidates:
                continue
            lead_doc = candidates[0]
            cid = str(lead_doc.metadata.get("chunk_id", ""))
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            graph_docs.append(
                Document(
                    page_content=lead_doc.page_content,
                    metadata={
                        **lead_doc.metadata,
                        "retrieval_score": 0.0,
                        "via_graph": True,
                    },
                )
            )

        return [*primary_docs, *graph_docs]

    def get_graph_context_notes(self, docs: list[Document]) -> list[str]:
        """Return unique note keys contributed via graph expansion."""
        return sorted(
            {
                str(d.metadata.get("note_key", ""))
                for d in docs
                if d.metadata.get("via_graph") and d.metadata.get("note_key")
            }
        )
