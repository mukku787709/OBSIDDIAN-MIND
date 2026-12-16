---
title: Reciprocal Rank Fusion
tags:
  - search
  - ai/rag
---

# Reciprocal Rank Fusion

Reciprocal Rank Fusion (RRF) merges ranked lists from heterogeneous retrievers without needing score calibration.

## Formula

For each candidate document $d$, RRF computes `1 / (k + rank(d))` across dense and [[BM25 Lexical Search]] result lists, feeding the fused top-$k$ chunks into [[Retrieval-Augmented Generation]].
