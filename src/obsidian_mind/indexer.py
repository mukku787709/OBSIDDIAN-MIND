"""Incremental Obsidian vault indexer backed by ChromaDB and a SHA-256 manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from obsidian_mind.config import Settings
from obsidian_mind.graph import VaultGraph
from obsidian_mind.models import IndexStats, ParsedNote
from obsidian_mind.parser import chunk_note, load_vault
from obsidian_mind.providers import build_embeddings


class VaultIndexer:
    """Incrementally syncs Obsidian Markdown notes into ChromaDB and builds VaultGraph."""

    MANIFEST_FILENAME = "manifest.json"

    def __init__(
        self,
        settings: Settings,
        embeddings: Embeddings | None = None,
    ) -> None:
        self.settings = settings
        self.persist_dir = Path(settings.persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.persist_dir / self.MANIFEST_FILENAME

        self.embeddings = embeddings or build_embeddings(settings)
        self.vector_store = Chroma(
            collection_name=settings.collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.persist_dir / "chroma"),
        )
        self.notes: list[ParsedNote] = []
        self.graph: VaultGraph = VaultGraph()
        self.documents: list[Document] = []

    def _load_manifest(self) -> dict[str, dict[str, Any]]:
        if not self.manifest_path.exists():
            return {}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}

    def _save_manifest(self, manifest: dict[str, dict[str, Any]]) -> None:
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def sync(self, force_reindex: bool = False) -> IndexStats:
        """Incrementally index added, updated, and deleted vault notes."""
        vault_path = Path(self.settings.vault_path).resolve()
        parsed_notes = load_vault(vault_path, self.settings.ignore_dirs)
        self.notes = parsed_notes
        self.graph = VaultGraph(parsed_notes)

        previous_manifest = {} if force_reindex else self._load_manifest()
        if force_reindex:
            existing_ids = self.vector_store.get().get("ids", [])
            if existing_ids:
                self.vector_store.delete(ids=existing_ids)

        current_by_key = {note.note_key: note for note in parsed_notes}
        new_manifest: dict[str, dict[str, Any]] = {}

        added = 0
        updated = 0
        unchanged = 0
        deleted = 0

        ids_to_delete: list[str] = []
        docs_to_add: list[Document] = []
        ids_to_add: list[str] = []

        # Detect deleted notes
        for old_key, entry in previous_manifest.items():
            if old_key not in current_by_key:
                deleted += 1
                ids_to_delete.extend(entry.get("chunk_ids", []))

        all_chunks: list[Document] = []

        # Detect added, modified, and unchanged notes
        for note in parsed_notes:
            note_chunks = chunk_note(
                note,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            all_chunks.extend(note_chunks)
            chunk_ids = [doc.metadata["chunk_id"] for doc in note_chunks]

            prev_entry = previous_manifest.get(note.note_key)
            if prev_entry is None:
                added += 1
                docs_to_add.extend(note_chunks)
                ids_to_add.extend(chunk_ids)
            elif prev_entry.get("content_hash") != note.content_hash:
                updated += 1
                ids_to_delete.extend(prev_entry.get("chunk_ids", []))
                docs_to_add.extend(note_chunks)
                ids_to_add.extend(chunk_ids)
            else:
                unchanged += 1

            new_manifest[note.note_key] = {
                "content_hash": note.content_hash,
                "rel_path": note.rel_path,
                "chunk_ids": chunk_ids,
            }

        if ids_to_delete:
            self.vector_store.delete(ids=ids_to_delete)
        if docs_to_add:
            self.vector_store.add_documents(documents=docs_to_add, ids=ids_to_add)

        self._save_manifest(new_manifest)
        self.documents = all_chunks

        return IndexStats(
            vault_path=str(vault_path),
            total_notes=len(parsed_notes),
            added=added,
            updated=updated,
            deleted=deleted,
            unchanged=unchanged,
            total_chunks=len(all_chunks),
        )

    def ensure_loaded(self) -> None:
        """Load vault graph and documents into memory if sync hasn't been called yet."""
        if not self.notes:
            self.sync(force_reindex=False)
