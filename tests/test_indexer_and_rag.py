"""Integration tests for incremental Chroma indexing, hybrid retrieval, and LangChain chains."""

from __future__ import annotations

import shutil
from pathlib import Path

from obsidian_mind.chains import ObsidianCopilot
from obsidian_mind.config import get_settings
from obsidian_mind.indexer import VaultIndexer
from obsidian_mind.retriever import GraphAugmentedRetriever


def _copy_sample_vault(dest: Path) -> Path:
    src = Path(__file__).resolve().parent.parent / "sample_vault"
    target = dest / "vault"
    shutil.copytree(src, target)
    return target


def test_incremental_sync_handles_add_update_and_delete(tmp_path: Path) -> None:
    vault = _copy_sample_vault(tmp_path)
    db_dir = tmp_path / "db"
    settings = get_settings(vault_path=vault, persist_dir=db_dir)
    indexer = VaultIndexer(settings)

    first = indexer.sync()
    assert first.total_notes == 9
    assert first.added == 9
    assert first.updated == 0
    assert first.deleted == 0

    # Re-running without edits should report all unchanged
    second = indexer.sync()
    assert second.added == 0
    assert second.updated == 0
    assert second.unchanged == 9

    # Modify one note, add one note, delete one note
    (vault / "Inbox" / "Unlinked Idea - Agent Memory.md").unlink()
    (vault / "Concepts" / "Vector Databases.md").write_text(
        "# Vector Databases\nUpdated content about quantized embeddings and [[RAG]].\n",
        encoding="utf-8",
    )
    (vault / "Concepts" / "Graph RAG.md").write_text(
        "# Graph RAG\nCombines [[Retrieval-Augmented Generation]] with knowledge graphs.\n",
        encoding="utf-8",
    )

    third = indexer.sync()
    assert third.added == 1
    assert third.updated == 1
    assert third.deleted == 1
    assert third.unchanged == 7
    assert third.total_notes == 9


def test_hybrid_retriever_tag_filter_and_graph_expansion(tmp_path: Path) -> None:
    vault = _copy_sample_vault(tmp_path)
    settings = get_settings(vault_path=vault, persist_dir=tmp_path / "db")
    indexer = VaultIndexer(settings)
    indexer.sync()

    retriever = GraphAugmentedRetriever(
        indexer=indexer,
        top_k=3,
        graph_hops=1,
        tag_filter="ai/rag",
    )
    docs = retriever.invoke("How does reciprocal rank fusion improve retrieval?")
    assert docs
    for doc in docs:
        if not doc.metadata.get("via_graph"):
            assert "ai/rag" in doc.metadata["tags"]


def test_copilot_ask_suggest_links_synthesize_and_tools(tmp_path: Path) -> None:
    vault = _copy_sample_vault(tmp_path)
    settings = get_settings(vault_path=vault, persist_dir=tmp_path / "db")
    copilot = ObsidianCopilot(settings)
    copilot.indexer.sync()

    # 1. Grounded Q&A
    ask_res = copilot.ask("Why does Reciprocal Rank Fusion combine BM25 and vector databases?")
    assert "Reciprocal Rank Fusion" in ask_res.answer or "BM25" in ask_res.answer
    assert len(ask_res.citations) >= 1
    assert any(c.wikilink.startswith("[[") for c in ask_res.citations)

    # 2. Smart link suggestion for orphan note
    suggest_res = copilot.suggest_links("Unlinked Idea - Agent Memory", max_suggestions=4)
    assert suggest_res.source_note == "Inbox/Unlinked Idea - Agent Memory"
    assert len(suggest_res.suggested_links) >= 1
    suggested_targets = {s.wikilink for s in suggest_res.suggested_links}
    assert any("Retrieval-Augmented Generation" in w or "Vector Databases" in w or "Second Brain Copilot" in w for w in suggested_targets)

    # 3. Synthesize MOC and save into vault
    moc = copilot.synthesize_moc("Retrieval-Augmented Generation", save=True)
    assert "---" in moc.markdown
    assert "type: moc" in moc.markdown
    assert "[[" in moc.markdown
    assert moc.saved_path is not None
    assert Path(moc.saved_path).exists()

    # 4. LangChain @tool wrappers work cleanly
    tools = {t.name: t for t in copilot.build_vault_tools()}
    assert set(tools.keys()) == {"search_vault", "get_note_connections", "find_concept_path"}
    search_out = tools["search_vault"].invoke({"query": "Transformer Attention"})
    assert "Transformer Attention" in search_out
    conn_out = tools["get_note_connections"].invoke({"note_title": "Second Brain Copilot"})
    assert "Concepts/Retrieval-Augmented Generation" in conn_out["outlinks"]
