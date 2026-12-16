---
title: Vector Databases
tags:
  - databases
  - ai/rag
---

# Vector Databases

Vector databases store dense high-dimensional embeddings and support approximate nearest neighbor (ANN) search over unstructured text chunks.

## Indexing Tradeoffs

Algorithms like [[HNSW Indexing]] balance query latency, memory footprint, and recall. Pairing vector search with metadata filters (tags, folders, timestamps) keeps [[Retrieval-Augmented Generation]] fast and accurate.
