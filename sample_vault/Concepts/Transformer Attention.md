---
title: Transformer Attention
aliases:
  - Self-Attention
tags:
  - ml/transformers
  - llm
---

# Transformer Attention

Self-attention allows every token in a sequence to attend to every other token by computing scaled dot products between Queries, Keys, and Values.

## Quadratic Bottleneck

Standard attention scales $O(n^2)$ with sequence length, which motivates [[Context Window Scaling]] techniques and external retrieval memory.
