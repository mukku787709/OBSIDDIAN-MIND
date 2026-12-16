"""Obsidian-native Markdown parser and heading-aware LangChain chunker."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import yaml
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from obsidian_mind.models import ParsedNote

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_EMBED_RE = re.compile(r"!\[\[([^\]]+)\]\]")
_WIKILINK_RE = re.compile(r"(?<!!)\[\[([^\]]+)\]\]")
_INLINE_TAG_RE = re.compile(r"(?<![\w/])#([A-Za-z][A-Za-z0-9_/-]*)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


def _mask_code(text: str) -> str:
    """Replace fenced and inline code spans with spaces to avoid false link/tag matches."""
    masked = _FENCED_CODE_RE.sub(" ", text)
    return _INLINE_CODE_RE.sub(" ", masked)


def _normalize_wikilink_target(raw_inner: str) -> str:
    """Extract canonical target note name from `[[Folder/Note#Heading|Alias]]`."""
    target = raw_inner.split("|", 1)[0]
    target = target.split("#", 1)[0]
    target = target.strip()
    if target.lower().endswith(".md"):
        target = target[:-3]
    return target


def _coerce_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


def parse_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Split YAML frontmatter from Markdown body, returning ({}, raw_text) on invalid YAML."""
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text

    yaml_block = match.group(1)
    body = raw_text[match.end() :]
    try:
        parsed = yaml.safe_load(yaml_block)
        if not isinstance(parsed, dict):
            parsed = {}
    except yaml.YAMLError:
        parsed = {}
    return parsed, body


def discover_notes(
    vault_root: Path,
    ignore_dirs: tuple[str, ...] = (".obsidian", ".trash", ".git", ".obsidian_mind_db"),
) -> list[Path]:
    """Recursively discover all `.md` files in an Obsidian vault, skipping hidden/ignored dirs."""
    vault_root = vault_root.resolve()
    if not vault_root.exists():
        raise FileNotFoundError(f"Obsidian vault path does not exist: {vault_root}")

    notes: list[Path] = []
    ignore_set = set(ignore_dirs)
    for path in sorted(vault_root.rglob("*.md")):
        rel_parts = path.relative_to(vault_root).parts
        if any(part in ignore_set or (part.startswith(".") and part != ".") for part in rel_parts[:-1]):
            continue
        notes.append(path)
    return notes


def parse_note(file_path: Path, vault_root: Path) -> ParsedNote:
    """Parse an Obsidian Markdown file into a structured ParsedNote."""
    vault_root = vault_root.resolve()
    file_path = file_path.resolve()
    raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    content_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()

    rel_path = file_path.relative_to(vault_root).as_posix()
    note_key = rel_path[:-3] if rel_path.lower().endswith(".md") else rel_path
    title = file_path.stem

    frontmatter, body = parse_frontmatter(raw_text)
    masked_body = _mask_code(body)

    # Combine YAML frontmatter tags and inline #tags while preserving order
    fm_tags = [t.lstrip("#") for t in _coerce_str_list(frontmatter.get("tags"))]
    inline_tags = _INLINE_TAG_RE.findall(masked_body)
    tags = list(dict.fromkeys([*fm_tags, *inline_tags]))

    aliases = _coerce_str_list(frontmatter.get("aliases") or frontmatter.get("alias"))

    outlinks: list[str] = []
    for match in _WIKILINK_RE.finditer(masked_body):
        target = _normalize_wikilink_target(match.group(1))
        if target and target not in outlinks:
            outlinks.append(target)

    embeds: list[str] = []
    for match in _EMBED_RE.finditer(masked_body):
        target = _normalize_wikilink_target(match.group(1))
        if target and target not in embeds:
            embeds.append(target)

    headings = [m.group(2).strip() for m in _HEADING_RE.finditer(masked_body)]

    return ParsedNote(
        rel_path=rel_path,
        note_key=note_key,
        title=title,
        frontmatter=frontmatter,
        aliases=aliases,
        tags=tags,
        outlinks=outlinks,
        embeds=embeds,
        headings=headings,
        body=body.strip(),
        content_hash=content_hash,
    )


def load_vault(
    vault_root: Path,
    ignore_dirs: tuple[str, ...] = (".obsidian", ".trash", ".git", ".obsidian_mind_db"),
) -> list[ParsedNote]:
    """Discover and parse every Markdown note inside an Obsidian vault."""
    return [parse_note(p, vault_root) for p in discover_notes(vault_root, ignore_dirs)]


def chunk_note(
    note: ParsedNote,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[Document]:
    """Split a ParsedNote into heading-aware LangChain Documents with Obsidian metadata."""
    text = note.body.strip()
    if not text:
        text = note.title

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
        ],
        strip_headers=False,
    )
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    header_docs = header_splitter.split_text(text)
    if not header_docs:
        header_docs = [Document(page_content=text, metadata={})]

    split_docs = char_splitter.split_documents(header_docs)
    if not split_docs:
        split_docs = [Document(page_content=text, metadata={})]

    tags_str = ", ".join(note.tags)
    outlinks_str = ", ".join(note.outlinks)
    folder = note.rel_path.rsplit("/", 1)[0] if "/" in note.rel_path else ""

    final_docs: list[Document] = []
    for idx, doc in enumerate(split_docs):
        heading_parts = [
            doc.metadata[k]
            for k in ("h1", "h2", "h3")
            if k in doc.metadata and str(doc.metadata[k]).strip()
        ]
        heading_path = " > ".join(heading_parts)
        prefix = f"[{note.title}" + (f" | {heading_path}" if heading_path else "") + "]\n"

        # ChromaDB only accepts primitive metadata values (str, int, float, bool)
        metadata = {
            "note_key": note.note_key,
            "note_title": note.title,
            "rel_path": note.rel_path,
            "folder": folder,
            "heading_path": heading_path,
            "tags": tags_str,
            "outlinks": outlinks_str,
            "content_hash": note.content_hash,
            "chunk_index": idx,
            "chunk_id": f"{note.note_key}::chunk_{idx}",
        }
        final_docs.append(
            Document(
                page_content=prefix + doc.page_content.strip(),
                metadata=metadata,
            )
        )
    return final_docs
