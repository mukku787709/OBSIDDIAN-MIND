"""LangChain LCEL pipelines and agent tools for ObsidianMind."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.tools import BaseTool, tool

from obsidian_mind.config import Settings
from obsidian_mind.indexer import VaultIndexer
from obsidian_mind.models import (
    AskResult,
    LinkSuggestion,
    QueryCitation,
    SuggestLinksResult,
    SynthesisResult,
)
from obsidian_mind.providers import build_chat_model
from obsidian_mind.retriever import GraphAugmentedRetriever


def _format_context_docs(docs: list[Document]) -> str:
    blocks: list[str] = []
    for doc in docs:
        title = doc.metadata.get("note_title", "Untitled")
        heading = doc.metadata.get("heading_path", "")
        header = f"[Source: {title}" + (f" | {heading}" if heading else "") + "]"
        blocks.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(blocks)


def _slugify_filename(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "", name).strip()
    return cleaned or "Synthesis"


class ObsidianCopilot:
    """High-level orchestrator exposing LCEL RAG Q&A, Link Suggestion, MOC Synthesis, and Agent Tools."""

    def __init__(
        self,
        settings: Settings,
        indexer: VaultIndexer | None = None,
        llm: BaseChatModel | None = None,
    ) -> None:
        self.settings = settings
        self.indexer = indexer or VaultIndexer(settings)
        self.llm = llm or build_chat_model(settings)

    def _make_retriever(
        self,
        top_k: int | None = None,
        graph_hops: int | None = None,
        tag_filter: str | None = None,
        folder_filter: str | None = None,
    ) -> GraphAugmentedRetriever:
        return GraphAugmentedRetriever(
            indexer=self.indexer,
            top_k=top_k if top_k is not None else self.settings.top_k,
            graph_hops=graph_hops if graph_hops is not None else self.settings.graph_hops,
            hybrid_alpha=self.settings.hybrid_alpha,
            tag_filter=tag_filter,
            folder_filter=folder_filter,
        )

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        graph_hops: int | None = None,
        tag_filter: str | None = None,
        folder_filter: str | None = None,
    ) -> AskResult:
        """Answer a question using Graph-Augmented Hybrid RAG over the Obsidian vault."""
        self.indexer.ensure_loaded()
        retriever = self._make_retriever(
            top_k=top_k,
            graph_hops=graph_hops,
            tag_filter=tag_filter,
            folder_filter=folder_filter,
        )
        docs = retriever.invoke(question)

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "You are ObsidianMind, a personal knowledge assistant grounded strictly in the user's "
                        "Obsidian vault notes. Cite supporting notes inline using Obsidian [[Note Title]] or "
                        "[[Note Title#Section]] syntax. If the context lacks the answer, say so clearly."
                    ),
                ),
                (
                    "human",
                    "Question: {question}\n\nVault Context:\n{context}\n\nProvide a concise, well-cited answer:",
                ),
            ]
        )

        chain = (
            {
                "context": RunnableLambda(lambda _: _format_context_docs(docs)),
                "question": RunnablePassthrough(),
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        answer = chain.invoke(question)

        citations: list[QueryCitation] = []
        seen_keys: set[tuple[str, str]] = set()
        for doc in docs:
            title = str(doc.metadata.get("note_title", "Untitled"))
            rel_path = str(doc.metadata.get("rel_path", ""))
            heading = str(doc.metadata.get("heading_path", ""))
            dedup_key = (rel_path, heading)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            wikilink = f"[[{title}#{heading.split(' > ')[-1]}]]" if heading else f"[[{title}]]"
            snippet = re.sub(r"^\[[^\]]+\]\s*", "", doc.page_content).strip()[:220]
            citations.append(
                QueryCitation(
                    note_title=title,
                    rel_path=rel_path,
                    wikilink=wikilink,
                    heading_path=heading,
                    score=float(doc.metadata.get("retrieval_score", 0.0)),
                    via_graph=bool(doc.metadata.get("via_graph", False)),
                    snippet=snippet,
                )
            )

        return AskResult(
            question=question,
            answer=answer,
            citations=citations,
            graph_context_notes=retriever.get_graph_context_notes(docs),
        )

    def suggest_links(self, note_ref: str, max_suggestions: int = 5) -> SuggestLinksResult:
        """Recommend missing [[wikilinks]] and #tags for an Obsidian note to eliminate orphans."""
        self.indexer.ensure_loaded()
        resolved_key = self.indexer.graph.resolve_target(note_ref)
        if not resolved_key or resolved_key not in self.indexer.graph.notes_by_key:
            raise ValueError(f"Note '{note_ref}' not found in Obsidian vault.")

        source_note = self.indexer.graph.notes_by_key[resolved_key]
        existing_resolved = set(self.indexer.graph.get_outlinks(resolved_key))

        # Query vector store with the note's title + body
        query_text = f"{source_note.title}\n{source_note.body[:1500]}"
        candidates = self.indexer.vector_store.similarity_search_with_score(
            query_text,
            k=max(max_suggestions * 4, 15),
        )

        # Aggregate best similarity score per candidate note
        best_by_note: dict[str, tuple[float, Document]] = {}
        for doc, distance in candidates:
            target_key = str(doc.metadata.get("note_key", ""))
            if not target_key or target_key == resolved_key or target_key in existing_resolved:
                continue
            # Convert distance to bounded [0, 1] similarity
            sim = round(1.0 / (1.0 + max(float(distance), 0.0)), 4)
            prev = best_by_note.get(target_key)
            if prev is None or sim > prev[0]:
                best_by_note[target_key] = (sim, doc)

        sorted_candidates = sorted(
            best_by_note.items(),
            key=lambda item: item[1][0],
            reverse=True,
        )[:max_suggestions]

        rationale_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "TASK: SUGGEST_LINKS\nExplain briefly why two Obsidian notes should be linked."),
                (
                    "human",
                    (
                        "Source Note: {source_title}\nTarget Note: {target_title}\n"
                        "Target Excerpt: {excerpt}\nOne-sentence reason to link:"
                    ),
                ),
            ]
        )
        rationale_chain = rationale_prompt | self.llm | StrOutputParser()

        suggestions: list[LinkSuggestion] = []
        candidate_tags: dict[str, int] = {}
        existing_tags = {t.lower() for t in source_note.tags}

        for target_key, (sim, doc) in sorted_candidates:
            target_note = self.indexer.graph.notes_by_key.get(target_key)
            target_title = target_note.title if target_note else str(doc.metadata.get("note_title", target_key))
            shared_tags = sorted((set(source_note.tags) & set(target_note.tags)) if target_note else set())

            if self.settings.llm_provider == "local":
                reason = (
                    f"Shares tag(s) {', '.join('#' + t for t in shared_tags)} and high semantic overlap."
                    if shared_tags
                    else "High semantic similarity in concepts and terminology."
                )
            else:
                reason = rationale_chain.invoke(
                    {
                        "source_title": source_note.title,
                        "target_title": target_title,
                        "excerpt": doc.page_content[:300],
                    }
                ).strip()

            suggestions.append(
                LinkSuggestion(
                    target_note=target_key,
                    wikilink=f"[[{target_title}]]",
                    reason=reason,
                    similarity_score=sim,
                )
            )
            if target_note:
                for tag in target_note.tags:
                    if tag.lower() not in existing_tags:
                        candidate_tags[tag] = candidate_tags.get(tag, 0) + 1

        suggested_tags = [
            f"#{tag}"
            for tag, _ in sorted(candidate_tags.items(), key=lambda kv: kv[1], reverse=True)[:5]
        ]

        return SuggestLinksResult(
            source_note=resolved_key,
            existing_outlinks=source_note.outlinks,
            suggested_links=suggestions,
            suggested_tags=suggested_tags,
        )

    def synthesize_moc(
        self,
        topic: str,
        top_k: int = 6,
        save: bool = False,
        output_filename: str | None = None,
    ) -> SynthesisResult:
        """Synthesize an Obsidian Map of Content (MOC) note for a topic across vault notes."""
        self.indexer.ensure_loaded()
        retriever = self._make_retriever(top_k=top_k, graph_hops=1)
        docs = retriever.invoke(topic)

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "TASK: SYNTHESIZE_MOC\n"
                        "You are an Obsidian knowledge architect. Synthesize the retrieved notes into clean "
                        "Markdown sections (Overview, Key Connected Notes, Open Questions & Next Links) using "
                        "[[Note Title]] wikilinks for every referenced note."
                    ),
                ),
                (
                    "human",
                    "Topic: {topic}\n\nRetrieved Notes:\n{context}\n\nGenerate the MOC Markdown body:",
                ),
            ]
        )
        chain = (
            {
                "topic": RunnablePassthrough(),
                "context": RunnableLambda(lambda _: _format_context_docs(docs)),
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        synthesized_body = chain.invoke(topic).strip()

        source_notes = sorted(
            {str(d.metadata.get("note_key", "")) for d in docs if d.metadata.get("note_key")}
        )
        moc_title = f"MOC - {topic}"
        tag_slug = re.sub(r"[^a-z0-9-]+", "-", topic.lower()).strip("-") or "topic"
        markdown = (
            f"---\n"
            f"title: \"{moc_title}\"\n"
            f"type: moc\n"
            f"tags:\n"
            f"  - moc\n"
            f"  - {tag_slug}\n"
            f"---\n\n"
            f"# {moc_title}\n\n"
            f"{synthesized_body}\n"
        )

        saved_path: str | None = None
        if save:
            fname = output_filename or f"{_slugify_filename(moc_title)}.md"
            if not fname.lower().endswith(".md"):
                fname += ".md"
            target_file = Path(self.settings.vault_path).resolve() / fname
            target_file.write_text(markdown, encoding="utf-8")
            saved_path = str(target_file)

        return SynthesisResult(
            topic=topic,
            title=moc_title,
            markdown=markdown,
            source_notes=source_notes,
            saved_path=saved_path,
        )

    def build_vault_tools(self) -> list[BaseTool]:
        """Expose Obsidian search and graph traversal as LangChain @tool functions."""
        copilot = self

        @tool
        def search_vault(query: str) -> str:
            """Search the Obsidian vault using hybrid vector + BM25 + graph retrieval."""
            docs = copilot._make_retriever(top_k=4, graph_hops=1).invoke(query)
            return _format_context_docs(docs) or "No matching notes found."

        @tool
        def get_note_connections(note_title: str) -> dict[str, Any]:
            """Inspect backlinks, outlinks, and 1-hop neighbors for a given Obsidian note."""
            copilot.indexer.ensure_loaded()
            return {
                "note": note_title,
                "outlinks": copilot.indexer.graph.get_outlinks(note_title),
                "backlinks": copilot.indexer.graph.get_backlinks(note_title),
                "neighbors": copilot.indexer.graph.get_neighbors(note_title, hops=1),
            }

        @tool
        def find_concept_path(source_note: str, target_note: str) -> list[str] | str:
            """Find the shortest wikilink path connecting two Obsidian notes."""
            copilot.indexer.ensure_loaded()
            path = copilot.indexer.graph.shortest_path(source_note, target_note)
            return path if path is not None else "No link path connects those notes."

        return [search_vault, get_note_connections, find_concept_path]
