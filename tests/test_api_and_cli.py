"""API and CLI end-to-end tests for ObsidianMind."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from obsidian_mind.api import create_app
from obsidian_mind.cli import app as cli_app
from obsidian_mind.config import get_settings


def _copy_sample_vault(dest: Path) -> Path:
    src = Path(__file__).resolve().parent.parent / "sample_vault"
    target = dest / "vault"
    shutil.copytree(src, target)
    return target


def test_fastapi_endpoints(tmp_path: Path) -> None:
    vault = _copy_sample_vault(tmp_path)
    settings = get_settings(vault_path=vault, persist_dir=tmp_path / "db")
    client = TestClient(create_app(settings))

    assert client.get("/").status_code == 200
    assert client.get("/health").json() == {"status": "ok", "provider": "local"}

    idx = client.post("/index", json={"force_reindex": False})
    assert idx.status_code == 200
    assert idx.json()["total_notes"] == 9

    ask = client.post("/ask", json={"question": "What is Self-Attention?", "graph_hops": 1})
    assert ask.status_code == 200
    assert len(ask.json()["citations"]) >= 1

    suggest = client.post(
        "/suggest-links",
        json={"note_ref": "Inbox/Unlinked Idea - Agent Memory", "max_suggestions": 3},
    )
    assert suggest.status_code == 200
    assert len(suggest.json()["suggested_links"]) >= 1

    synth = client.post("/synthesize", json={"topic": "Hybrid Search", "save": False})
    assert synth.status_code == 200
    assert "MOC - Hybrid Search" in synth.json()["markdown"]

    stats = client.get("/graph/stats")
    assert stats.status_code == 200
    assert stats.json()["total_notes"] == 9

    nbrs = client.get("/graph/neighbors/RAG")
    assert nbrs.status_code == 200
    assert nbrs.json()["note_key"] == "Concepts/Retrieval-Augmented Generation"


def test_cli_commands(tmp_path: Path) -> None:
    vault = _copy_sample_vault(tmp_path)
    db_dir = tmp_path / "db"
    runner = CliRunner()

    res_index = runner.invoke(cli_app, ["index", "--vault", str(vault), "--db", str(db_dir)])
    assert res_index.exit_code == 0
    assert "9" in res_index.output

    res_ask = runner.invoke(
        cli_app,
        ["ask", "How does BM25 help RAG?", "--vault", str(vault), "--db", str(db_dir)],
    )
    assert res_ask.exit_code == 0
    assert "Grounded Vault Citations" in res_ask.output

    res_stats = runner.invoke(
        cli_app,
        ["graph-stats", "--vault", str(vault), "--db", str(db_dir)],
    )
    assert res_stats.exit_code == 0
    assert "Orphan Notes" in res_stats.output

    res_path = runner.invoke(
        cli_app,
        ["path", "Knowledge Graph Design", "Transformer Attention", "--vault", str(vault), "--db", str(db_dir)],
    )
    assert res_path.exit_code == 0
    assert "->" in res_path.output
