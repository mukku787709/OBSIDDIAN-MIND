"""Bidirectional Obsidian link graph built on NetworkX."""

from __future__ import annotations

from collections import Counter
from typing import Any

import networkx as nx

from obsidian_mind.models import BrokenLink, GraphStats, HubNote, ParsedNote


def _compute_pagerank(
    graph: nx.DiGraph,
    damping: float = 0.85,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Pure-Python power-iteration PageRank avoiding heavy scipy dependency."""
    nodes = list(graph.nodes)
    n = len(nodes)
    if n == 0:
        return {}

    ranks = {node: 1.0 / n for node in nodes}
    out_degrees = {node: graph.out_degree(node) for node in nodes}
    dangling = [node for node in nodes if out_degrees[node] == 0]
    base = (1.0 - damping) / n

    for _ in range(max_iter):
        dangling_sum = damping * sum(ranks[node] for node in dangling) / n
        new_ranks: dict[str, float] = {}
        diff = 0.0
        for node in nodes:
            inbound_sum = sum(
                ranks[pred] / out_degrees[pred]
                for pred in graph.predecessors(node)
                if out_degrees[pred] > 0
            )
            val = base + dangling_sum + damping * inbound_sum
            new_ranks[node] = val
            diff += abs(val - ranks[node])
        ranks = new_ranks
        if diff < n * tol:
            break

    return ranks


class VaultGraph:
    """Directed knowledge graph capturing Obsidian [[wikilinks]], aliases, and backlinks."""

    def __init__(self, notes: list[ParsedNote] | None = None) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()
        self.notes_by_key: dict[str, ParsedNote] = {}
        self._lookup: dict[str, str] = {}
        self.broken_links: list[BrokenLink] = []

        if notes:
            self.build(notes)

    def build(self, notes: list[ParsedNote]) -> None:
        """Rebuild the directed link graph from parsed vault notes."""
        self.graph.clear()
        self.notes_by_key.clear()
        self._lookup.clear()
        self.broken_links.clear()

        for note in notes:
            self.notes_by_key[note.note_key] = note
            self.graph.add_node(
                note.note_key,
                title=note.title,
                rel_path=note.rel_path,
                tags=note.tags,
            )
            # Register canonical lookup keys (full note_key, title stem, and aliases)
            self._lookup[note.note_key.lower()] = note.note_key
            self._lookup.setdefault(note.title.lower(), note.note_key)
            for alias in note.aliases:
                self._lookup.setdefault(alias.lower(), note.note_key)

        for note in notes:
            for raw_target in note.outlinks:
                resolved = self.resolve_target(raw_target)
                if resolved and resolved != note.note_key:
                    self.graph.add_edge(note.note_key, resolved, raw_target=raw_target)
                elif not resolved:
                    self.broken_links.append(
                        BrokenLink(source_note=note.note_key, target=raw_target)
                    )

    def resolve_target(self, target: str) -> str | None:
        """Resolve a [[wikilink]] target, title, or alias to a canonical note_key."""
        cleaned = target.strip().lower().removesuffix(".md")
        if cleaned in self._lookup:
            return self._lookup[cleaned]

        # Support partial path matches like [[Folder/Note]] -> match trailing segment
        if "/" in cleaned:
            tail = cleaned.rsplit("/", 1)[-1]
            return self._lookup.get(tail)
        return None

    def get_backlinks(self, note_ref: str) -> list[str]:
        """Return note keys that link TO the given note."""
        key = self.resolve_target(note_ref)
        if not key or key not in self.graph:
            return []
        return sorted(self.graph.predecessors(key))

    def get_outlinks(self, note_ref: str) -> list[str]:
        """Return resolved note keys linked FROM the given note."""
        key = self.resolve_target(note_ref)
        if not key or key not in self.graph:
            return []
        return sorted(self.graph.successors(key))

    def get_neighbors(self, note_ref: str, hops: int = 1) -> list[dict[str, Any]]:
        """BFS neighborhood expansion across both outlinks and backlinks."""
        start = self.resolve_target(note_ref)
        if not start or start not in self.graph or hops <= 0:
            return []

        visited = {start}
        frontier = [(start, 0)]
        results: list[dict[str, Any]] = []

        while frontier:
            current, depth = frontier.pop(0)
            if depth >= hops:
                continue

            next_depth = depth + 1
            for nbr in sorted(self.graph.successors(current)):
                if nbr not in visited:
                    visited.add(nbr)
                    frontier.append((nbr, next_depth))
                    results.append(
                        {
                            "note_key": nbr,
                            "title": self.notes_by_key[nbr].title,
                            "distance": next_depth,
                            "relation": "outlink",
                            "via": current,
                        }
                    )
            for nbr in sorted(self.graph.predecessors(current)):
                if nbr not in visited:
                    visited.add(nbr)
                    frontier.append((nbr, next_depth))
                    results.append(
                        {
                            "note_key": nbr,
                            "title": self.notes_by_key[nbr].title,
                            "distance": next_depth,
                            "relation": "backlink",
                            "via": current,
                        }
                    )
        return results

    def shortest_path(self, source_ref: str, target_ref: str) -> list[str] | None:
        """Find the shortest undirected conceptual path between two Obsidian notes."""
        src = self.resolve_target(source_ref)
        dst = self.resolve_target(target_ref)
        if not src or not dst:
            return None
        undirected = self.graph.to_undirected()
        try:
            return nx.shortest_path(undirected, source=src, target=dst)
        except nx.NetworkXNoPath:
            return None

    def stats(self, top_n: int = 5) -> GraphStats:
        """Compute structural graph health metrics: orphans, broken links, hubs, and tag counts."""
        orphans = sorted(
            node
            for node in self.graph.nodes
            if self.graph.in_degree(node) == 0 and self.graph.out_degree(node) == 0
        )

        pagerank = _compute_pagerank(self.graph) if self.graph.number_of_nodes() > 0 else {}
        hubs = [
            HubNote(
                note_key=node,
                title=self.notes_by_key[node].title,
                in_degree=self.graph.in_degree(node),
                out_degree=self.graph.out_degree(node),
                pagerank=round(pagerank.get(node, 0.0), 4),
            )
            for node in self.graph.nodes
        ]
        hubs.sort(
            key=lambda h: (h.in_degree + h.out_degree, h.pagerank),
            reverse=True,
        )

        tag_counter: Counter[str] = Counter()
        for note in self.notes_by_key.values():
            tag_counter.update(note.tags)

        return GraphStats(
            total_notes=self.graph.number_of_nodes(),
            total_links=self.graph.number_of_edges(),
            orphan_notes=orphans,
            broken_links=self.broken_links,
            hub_notes=hubs[:top_n],
            top_tags=dict(tag_counter.most_common(10)),
        )
