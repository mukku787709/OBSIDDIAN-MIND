---
title: Retrieval-Augmented Generation
aliases:
  - RAG
tags:
  - ai/rag
  - llm
status: evergreen
---

# Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) grounds LLM responses in external, verifiable knowledge bases rather than relying solely on parametric weights.

## Hybrid Retrieval Pipeline

Combining dense semantic similarity from [[Vector Databases]] with lexical scoring from [[BM25 Lexical Search]] via [[Reciprocal Rank Fusion]] improves recall on exact identifiers, acronyms, and rare domain terms.

## Why Graph Context Matters

In personal knowledge bases like Obsidian, concepts span multiple atomic notes. Traversing 1-hop `[[wikilinks]]` surfaces architectural context such as [[Transformer Attention]] and [[Context Window Scaling]] that pure chunk similarity might miss.
