"""Tests for Obsidian Markdown parsing, chunking, and NetworkX knowledge graph."""

from __future__ import annotations

from pathlib import Path

from obsidian_mind.graph import VaultGraph
from obsidian_mind.parser import chunk_note, discover_notes, load_vault, parse_note


def test_parse_note_extracts_frontmatter_tags_aliases_and_ignores_code(tmp_path: Path) -> None:
    note_file = tmp_path / "Concepts" / "Sample Note.md"
    note_file.parent.mkdir(parents=True)
    note_file.write_text(
        """---
title: Sample Note
aliases: [SN, SampleAlias]
tags:
  - ai/rag
  - obsidian
---

# Main Heading

Linking to [[Target Note|Display Alias]] and [[Folder/Sub Note#Section]].
Also an embed ![[diagram.png]] and inline #ml/transformers tag.

```python
# This #fake_tag and [[Fake Link]] inside code must be ignored
x = "[[NotALink]]"
```

Inline code `[[AlsoIgnored]] #ignored_tag` should be masked.
""",
        encoding="utf-8",
    )

    parsed = parse_note(note_file, tmp_path)
    assert parsed.rel_path == "Concepts/Sample Note.md"
    assert parsed.note_key == "Concepts/Sample Note"
    assert parsed.title == "Sample Note"
    assert parsed.aliases == ["SN", "SampleAlias"]
    assert parsed.tags == ["ai/rag", "obsidian", "ml/transformers"]
    assert parsed.outlinks == ["Target Note", "Folder/Sub Note"]
    assert parsed.embeds == ["diagram.png"]
    assert "Main Heading" in parsed.headings


def test_discover_notes_ignores_obsidian_and_hidden_dirs(tmp_path: Path) -> None:
    (tmp_path / ".obsidian").mkdir()
    (tmp_path / ".obsidian" / "workspace.md").write_text("ignored", encoding="utf-8")
    (tmp_path / ".trash").mkdir()
    (tmp_path / ".trash" / "old.md").write_text("ignored", encoding="utf-8")
    (tmp_path / "Valid.md").write_text("# Valid", encoding="utf-8")

    found = discover_notes(tmp_path)
    assert [p.name for p in found] == ["Valid.md"]


def test_chunk_note_preserves_heading_breadcrumbs_and_chroma_primitives(tmp_path: Path) -> None:
    note_file = tmp_path / "RAG.md"
    note_file.write_text(
        """---
tags: [ai, search]
---

# Retrieval
Intro text about retrieval.

## Hybrid Fusion
Details about [[BM25]] and vector search.
""",
        encoding="utf-8",
    )
    parsed = parse_note(note_file, tmp_path)
    docs = chunk_note(parsed, chunk_size=500, chunk_overlap=50)

    assert len(docs) >= 2
    assert any("Retrieval > Hybrid Fusion" in d.metadata["heading_path"] for d in docs)
    for d in docs:
        for val in d.metadata.values():
            assert isinstance(val, (str, int, float, bool))


def test_vault_graph_aliases_backlinks_orphans_broken_and_paths(tmp_path: Path) -> None:
    sample_vault = Path(__file__).resolve().parent.parent / "sample_vault"
    notes = load_vault(sample_vault)
    graph = VaultGraph(notes)
    stats = graph.stats()

    assert stats.total_notes == 9
    assert "Inbox/Unlinked Idea - Agent Memory" in stats.orphan_notes
    assert any(b.target == "HNSW Indexing" for b in stats.broken_links)

    # Alias resolution: Second Brain Copilot links to [[RAG]] -> Retrieval-Augmented Generation
    backlinks = graph.get_backlinks("Retrieval-Augmented Generation")
    assert "Projects/Second Brain Copilot" in backlinks

    # Shortest path across concepts
    path = graph.shortest_path("Knowledge Graph Design", "BM25 Lexical Search")
    assert path is not None
    assert path[0] == "Projects/Knowledge Graph Design"
    assert path[-1] == "Concepts/BM25 Lexical Search"

    # Multi-hop neighbor traversal
    neighbors = graph.get_neighbors("Second Brain Copilot", hops=2)
    neighbor_keys = {n["note_key"] for n in neighbors}
    assert "Concepts/Retrieval-Augmented Generation" in neighbor_keys
