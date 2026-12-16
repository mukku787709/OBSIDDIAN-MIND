---
title: Second Brain Copilot
tags:
  - projects
  - obsidian
  - langchain
---

# Second Brain Copilot

A personal knowledge assistant built with LangChain LCEL, ChromaDB, and Obsidian vaults.

## Architecture Decisions

- Uses [[RAG]] with heading-aware Markdown chunking so citations point to exact note sections.
- Builds a directed link graph (see [[Knowledge Graph Design]]) to expand retrieved context along `[[wikilinks]]`.
- Runs incremental SHA-256 syncs so only modified notes are re-embedded.
