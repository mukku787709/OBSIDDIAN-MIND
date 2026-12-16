"""FastAPI application exposing ObsidianMind RAG, link suggestion, MOC synthesis, and graph APIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from obsidian_mind.chains import ObsidianCopilot
from obsidian_mind.config import Settings, get_settings
from obsidian_mind.indexer import VaultIndexer
from obsidian_mind.models import (
    AskResult,
    GraphStats,
    IndexStats,
    SuggestLinksResult,
    SynthesisResult,
)

_STATIC_HTML = Path(__file__).parent / "static" / "index.html"


class IndexRequest(BaseModel):
    force_reindex: bool = False


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)
    graph_hops: int | None = Field(default=None, ge=0, le=3)
    tag_filter: str | None = None
    folder_filter: str | None = None


class SuggestLinksRequest(BaseModel):
    note_ref: str = Field(min_length=1)
    max_suggestions: int = Field(default=5, ge=1, le=15)


class SynthesizeRequest(BaseModel):
    topic: str = Field(min_length=1)
    top_k: int = Field(default=6, ge=1, le=20)
    save: bool = False
    output_filename: str | None = None


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create a configured FastAPI instance for ObsidianMind."""
    cfg = settings or get_settings()
    indexer = VaultIndexer(cfg)
    copilot = ObsidianCopilot(settings=cfg, indexer=indexer)

    app = FastAPI(
        title="ObsidianMind API",
        description="Graph-Augmented RAG & Agentic Knowledge Copilot for Obsidian Vaults.",
        version="0.1.0",
    )

    @app.get("/", response_class=HTMLResponse)
    def web_ui() -> HTMLResponse:
        if _STATIC_HTML.exists():
            return HTMLResponse(content=_STATIC_HTML.read_text(encoding="utf-8"))
        return HTMLResponse(content="<h1>ObsidianMind API</h1>")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "provider": cfg.llm_provider}

    @app.post("/index", response_model=IndexStats)
    def sync_index(payload: IndexRequest | None = None) -> IndexStats:
        req = payload or IndexRequest()
        try:
            return indexer.sync(force_reindex=req.force_reindex)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/ask", response_model=AskResult)
    def ask_vault(req: AskRequest) -> AskResult:
        return copilot.ask(
            question=req.question,
            top_k=req.top_k,
            graph_hops=req.graph_hops,
            tag_filter=req.tag_filter,
            folder_filter=req.folder_filter,
        )

    @app.post("/suggest-links", response_model=SuggestLinksResult)
    def suggest_links(req: SuggestLinksRequest) -> SuggestLinksResult:
        try:
            return copilot.suggest_links(req.note_ref, max_suggestions=req.max_suggestions)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/synthesize", response_model=SynthesisResult)
    def synthesize_moc(req: SynthesizeRequest) -> SynthesisResult:
        return copilot.synthesize_moc(
            topic=req.topic,
            top_k=req.top_k,
            save=req.save,
            output_filename=req.output_filename,
        )

    @app.get("/notes")
    def list_notes() -> list[dict[str, Any]]:
        indexer.ensure_loaded()
        return [
            {
                "note_key": n.note_key,
                "title": n.title,
                "rel_path": n.rel_path,
                "tags": n.tags,
                "outlinks": n.outlinks,
            }
            for n in indexer.notes
        ]

    @app.get("/graph/stats", response_model=GraphStats)
    def graph_stats() -> GraphStats:
        indexer.ensure_loaded()
        return indexer.graph.stats()

    @app.get("/graph/neighbors/{note_ref:path}")
    def graph_neighbors(note_ref: str, hops: int = Query(default=1, ge=1, le=3)) -> dict[str, Any]:
        indexer.ensure_loaded()
        resolved = indexer.graph.resolve_target(note_ref)
        if not resolved:
            raise HTTPException(status_code=404, detail=f"Note '{note_ref}' not found.")
        return {
            "note_key": resolved,
            "outlinks": indexer.graph.get_outlinks(resolved),
            "backlinks": indexer.graph.get_backlinks(resolved),
            "neighbors": indexer.graph.get_neighbors(resolved, hops=hops),
        }

    @app.get("/graph/path")
    def graph_path(source: str, target: str) -> dict[str, Any]:
        indexer.ensure_loaded()
        chain = indexer.graph.shortest_path(source, target)
        return {"source": source, "target": target, "path": chain}

    return app


app = create_app()
