# ObsidianMind — Graph-Augmented RAG & Agentic Copilot for Obsidian

An end-to-end **LangChain + Obsidian + Knowledge Graph** AI engineering project that turns any Obsidian Markdown vault into a verifiable, graph-aware retrieval and synthesis assistant.

Unlike generic "chat with PDF/Markdown" demos, **ObsidianMind** natively understands Obsidian's knowledge-graph primitives—`[[wikilinks]]`, note aliases, backlinks, YAML frontmatter, nested `#tags`, and heading hierarchies—and fuses **hybrid vector + BM25 search** with **NetworkX graph traversal**.

---

## Architecture

```mermaid
flowchart LR
    V["Obsidian Vault (.md)"] --> P["Obsidian Parser\n(Frontmatter, [[Wikilinks]], #Tags)"]
    P --> C["Heading-Aware Chunker\n(H1 > H2 > H3 Breadcrumbs)"]
    P --> G["NetworkX DiGraph\n(Backlinks, Aliases, PageRank)"]
    C --> I["Incremental SHA-256 Indexer\n(ChromaDB + Manifest)"]
    I --> R["Graph-Augmented Hybrid Retriever\n(Dense + BM25 via RRF + k-Hop Expansion)"]
    G --> R
    R --> L["LangChain LCEL Pipelines\n(Grounded Q&A, Link Suggester, MOC Synthesizer)"]
    L --> UI["Typer CLI  |  FastAPI + Web UI  |  LangChain @tools"]
```

---

## Key Features

- **Obsidian-Native Parsing (`src/obsidian_mind/parser.py`)**: Extracts YAML frontmatter (`tags`, `aliases`), inline nested `#tags`, `[[wikilinks]]`, `[[note|alias]]`, `[[note#heading]]`, and `![[embeds]]` while masking fenced/inline code blocks to prevent false matches.
- **Heading-Breadcrumb Chunking**: Splits Markdown along `H1 > H2 > H3` boundaries using LangChain text splitters so citations point directly to exact `[[Note Title#Section]]` anchors.
- **Incremental SHA-256 Indexing (`src/obsidian_mind/indexer.py`)**: Tracks per-note content hashes and Chroma chunk IDs in a manifest so re-syncing only embeds added or modified notes and prunes deleted ones.
- **Graph-Augmented Hybrid Retrieval (`src/obsidian_mind/retriever.py`)**: Combines ChromaDB dense vector search and BM25 lexical ranking via **Reciprocal Rank Fusion (RRF)**, supports `#tag` and folder filters, and expands top hits across 1–2 hop `[[wikilink]]` neighbors.
- **Obsidian Workflows (`src/obsidian_mind/chains.py`)**:
  - **Grounded Q&A (`ask`)**: LangChain LCEL pipeline returning answers with inline `[[Note Title#Section]]` citations.
  - **Smart Link Suggester (`suggest-links`)**: Identifies unlinked semantic neighbors and recommends `[[wikilinks]]` + `#tags` to eliminate orphan notes.
  - **MOC Synthesizer (`synthesize`)**: Generates Obsidian Maps of Content (valid YAML frontmatter + linked overview) and can write them directly into the vault.
  - **Graph Health Analytics (`graph-stats` / `path`)**: Computes PageRank hub notes, orphan notes, broken `[[wikilinks]]`, and shortest conceptual paths between notes.
- **Pluggable Providers (`local`, `openai`, `ollama`, `gemini`)**: Runs **100% offline out-of-the-box** with a deterministic local embedding + extractive `BaseChatModel` fallback, or switches seamlessly via `.env` / `--provider` to OpenAI, Gemini, or local Ollama.

---

## Quickstart

### 1. Setup Environment

```bash
cd obsidian-mind
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e ".[dev,all-providers]"
```

### 2. Try the CLI on the Included Sample Vault

```bash
# 1. Incrementally index the sample Obsidian vault
obsidian-mind index --vault ./sample_vault

# 2. Ask a question with Graph-Augmented Hybrid RAG
obsidian-mind ask "How does Reciprocal Rank Fusion improve retrieval?" --vault ./sample_vault

# 3. Inspect knowledge graph health (hubs, orphans, broken links)
obsidian-mind graph-stats --vault ./sample_vault

# 4. Suggest missing [[wikilinks]] for an orphan note
obsidian-mind suggest-links "Unlinked Idea - Agent Memory" --vault ./sample_vault

# 5. Synthesize an Obsidian Map of Content (MOC) note
obsidian-mind synthesize "Retrieval-Augmented Generation" --vault ./sample_vault

# 6. Find shortest conceptual wikilink path between two notes
obsidian-mind path "Knowledge Graph Design" "Transformer Attention" --vault ./sample_vault
```

### 3. Launch the FastAPI Server & Web UI

```bash
obsidian-mind serve --vault ./sample_vault --port 8000
```

Open `http://127.0.0.1:8000` in your browser for the interactive dashboard, or explore the OpenAPI docs at `http://127.0.0.1:8000/docs`.

### 4. Run Tests & Linter

```bash
pytest -v
ruff check src tests
```

---

## Resume-Ready Project Summary & Bullet Points

### Project Title Options for Your Resume
- **ObsidianMind — Graph-Augmented RAG & Knowledge Copilot** *(Python, LangChain, ChromaDB, NetworkX, FastAPI)*
- **Graph-Augmented Agentic Second Brain for Obsidian Vaults** *(LangChain LCEL, Hybrid RAG, NetworkX, Typer)*

### Copy-Paste Resume Bullets (Tailored by Role)

**AI / LLM Engineer Focus**
- Built **ObsidianMind**, a Graph-Augmented RAG copilot using **LangChain LCEL**, **ChromaDB**, and **NetworkX** that combines dense vector search with **BM25** via **Reciprocal Rank Fusion (RRF)** and $k$-hop `[[wikilink]]` graph expansion for multi-hop reasoning across personal knowledge bases.
- Engineered an Obsidian-native Markdown parser and heading-breadcrumb chunker (`H1 > H2 > H3`) with code-block masking, YAML frontmatter/alias resolution, and SHA-256 incremental syncs to avoid redundant re-embedding on vault updates.
- Implemented automated knowledge-graph curation workflows—including semantic **missing-wikilink suggestion** for orphan notes, **Map of Content (MOC)** synthesis, and LangChain `@tool` wrappers—exposed via a **FastAPI** service, **Typer** CLI, and interactive web UI.

**Backend / Full-Stack SWE Focus**
- Designed a modular Python knowledge-retrieval service (**FastAPI**, **Pydantic v2**, **ChromaDB**, **NetworkX**) with typed REST endpoints, incremental manifest-based indexing, and pluggable LLM backends (OpenAI, Gemini, local Ollama, and offline deterministic testing mode).
- Built a bidirectional vault link analyzer computing PageRank hub centrality, orphan-note detection, broken-link audits, and shortest conceptual paths, backed by an automated `pytest` integration suite running 100% offline.

### Interview Talking Points (What Recruiters & Senior Engineers Ask)
1. **Why not just chunk Markdown with `RecursiveCharacterTextSplitter`?**
   Generic splitters lose section hierarchy and break Obsidian links/code blocks. Heading-breadcrumb chunking preserves parent context (`[Note | H1 > H2]`) and yields clickable `[[Note#Section]]` citations.
2. **Why Hybrid RRF + Graph Expansion?**
   Dense embeddings capture paraphrases, BM25 catches exact terms/acronyms, RRF fuses rankings without fragile score normalization, and 1-hop `[[wikilink]]` traversal pulls cross-referenced context from connected notes.
3. **How did you make LLM pipelines testable in CI without API keys?**
   Implemented a custom LangChain `BaseChatModel` and deterministic feature-hashed `Embeddings` provider so the exact same LCEL chains, ChromaDB index, FastAPI routes, and CLI commands run deterministically offline in `pytest`.
# OBSIDDIAN-MIND
