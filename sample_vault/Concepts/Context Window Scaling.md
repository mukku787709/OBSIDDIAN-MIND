---
title: Context Window Scaling
tags:
  - llm
  - systems
---

# Context Window Scaling

Long-context LLMs expand input capacity via RoPE scaling and KV-cache optimizations, building on [[Transformer Attention]].

## Retrieval vs Long Context

Even with 1M+ token windows, [[Retrieval-Augmented Generation]] reduces inference cost, lowers latency, and provides explicit source citations.
