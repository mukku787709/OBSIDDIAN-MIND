---
title: Knowledge Graph Design
tags:
  - graphs
  - obsidian
---

# Knowledge Graph Design

Modeling an Obsidian vault as a directed graph turns notes into nodes and `[[wikilinks]]` into edges.

## Metrics & Workflows

- PageRank and degree centrality identify core hub notes in [[Second Brain Copilot]].
- Zero-degree detection flags orphan notes that need cross-linking.
- BFS neighborhood traversal enriches RAG prompts with 1-hop backlinks.
