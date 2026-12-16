"""Typed domain models for ObsidianMind."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ParsedNote(BaseModel):
    """Structured representation of a single Obsidian Markdown note."""

    rel_path: str = Field(description="POSIX path relative to vault root (e.g. 'Concepts/RAG.md').")
    note_key: str = Field(description="Canonical identifier (rel_path without .md suffix).")
    title: str = Field(description="Note title derived from filename stem.")
    frontmatter: dict[str, Any] = Field(default_factory=dict)
    aliases: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    outlinks: list[str] = Field(default_factory=list)
    embeds: list[str] = Field(default_factory=list)
    headings: list[str] = Field(default_factory=list)
    body: str = Field(default="", description="Markdown body excluding YAML frontmatter.")
    content_hash: str = Field(description="SHA-256 hex digest of the raw file content.")


class IndexStats(BaseModel):
    """Summary of an incremental vault indexing run."""

    vault_path: str
    total_notes: int
    added: int
    updated: int
    deleted: int
    unchanged: int
    total_chunks: int


class QueryCitation(BaseModel):
    """A grounded citation pointing back to a specific Obsidian note and section."""

    note_title: str
    rel_path: str
    wikilink: str
    heading_path: str = ""
    score: float = 0.0
    via_graph: bool = False
    snippet: str = ""


class AskResult(BaseModel):
    """Response from the Graph-Augmented RAG Q&A pipeline."""

    question: str
    answer: str
    citations: list[QueryCitation] = Field(default_factory=list)
    graph_context_notes: list[str] = Field(default_factory=list)


class LinkSuggestion(BaseModel):
    """Recommended wikilink or tag for an Obsidian note."""

    target_note: str
    wikilink: str
    reason: str
    similarity_score: float


class SuggestLinksResult(BaseModel):
    """Suggested wikilinks and tags to enrich a note's graph connectivity."""

    source_note: str
    existing_outlinks: list[str] = Field(default_factory=list)
    suggested_links: list[LinkSuggestion] = Field(default_factory=list)
    suggested_tags: list[str] = Field(default_factory=list)


class SynthesisResult(BaseModel):
    """Generated Obsidian Map of Content (MOC) or topic synthesis note."""

    topic: str
    title: str
    markdown: str
    source_notes: list[str] = Field(default_factory=list)
    saved_path: str | None = None


class HubNote(BaseModel):
    """Highly connected note in the Obsidian knowledge graph."""

    note_key: str
    title: str
    in_degree: int
    out_degree: int
    pagerank: float


class BrokenLink(BaseModel):
    """Unresolved wikilink found inside a note."""

    source_note: str
    target: str


class GraphStats(BaseModel):
    """Knowledge graph health and structural analytics."""

    total_notes: int
    total_links: int
    orphan_notes: list[str] = Field(default_factory=list)
    broken_links: list[BrokenLink] = Field(default_factory=list)
    hub_notes: list[HubNote] = Field(default_factory=list)
    top_tags: dict[str, int] = Field(default_factory=dict)
