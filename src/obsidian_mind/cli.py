"""Rich Typer CLI for ObsidianMind."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from obsidian_mind.chains import ObsidianCopilot
from obsidian_mind.config import Settings, get_settings
from obsidian_mind.indexer import VaultIndexer

app = typer.Typer(
    name="obsidian-mind",
    help="Graph-Augmented RAG & Agentic Knowledge Copilot for Obsidian Vaults.",
    no_args_is_help=True,
)
console = Console()

VaultOpt = Annotated[Path, typer.Option("--vault", "-v", help="Obsidian vault directory.")]
DbOpt = Annotated[Path, typer.Option("--db", help="ChromaDB persistence directory.")]
ProviderOpt = Annotated[
    Literal["local", "openai", "ollama", "gemini"],
    typer.Option("--provider", "-p", help="LLM and embedding provider."),
]

DEFAULT_VAULT = Path("./sample_vault")
DEFAULT_DB = Path("./.obsidian_mind_db")


def _build_copilot(
    vault: Path,
    persist_dir: Path,
    provider: Literal["local", "openai", "ollama", "gemini"],
    model: str | None,
) -> tuple[Settings, VaultIndexer, ObsidianCopilot]:
    overrides: dict[str, object] = {
        "vault_path": vault,
        "persist_dir": persist_dir,
        "llm_provider": provider,
        "embedding_provider": "local" if provider == "local" else provider,
    }
    if model:
        overrides["llm_model"] = model
    settings = get_settings(**overrides)
    indexer = VaultIndexer(settings)
    copilot = ObsidianCopilot(settings=settings, indexer=indexer)
    return settings, indexer, copilot


@app.command()
def index(
    vault: VaultOpt = DEFAULT_VAULT,
    persist_dir: DbOpt = DEFAULT_DB,
    provider: ProviderOpt = "local",
    force: Annotated[
        bool, typer.Option("--force", "-f", help="Rebuild the entire vector index from scratch.")
    ] = False,
) -> None:
    """Incrementally index Markdown notes and rebuild the Obsidian link graph."""
    _, indexer, _ = _build_copilot(vault, persist_dir, provider, None)
    stats = indexer.sync(force_reindex=force)

    table = Table(title="ObsidianMind Index Sync")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold green")
    table.add_row("Vault", stats.vault_path)
    table.add_row("Total Notes", str(stats.total_notes))
    table.add_row("Added", str(stats.added))
    table.add_row("Updated", str(stats.updated))
    table.add_row("Deleted", str(stats.deleted))
    table.add_row("Unchanged", str(stats.unchanged))
    table.add_row("Total Chunks", str(stats.total_chunks))
    console.print(table)


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Question to ask your Obsidian vault.")],
    vault: VaultOpt = DEFAULT_VAULT,
    persist_dir: DbOpt = DEFAULT_DB,
    provider: ProviderOpt = "local",
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    tag: Annotated[str | None, typer.Option("--tag", "-t", help="Filter retrieval by #tag.")] = None,
    folder: Annotated[
        str | None, typer.Option("--folder", help="Filter retrieval by vault subfolder.")
    ] = None,
    top_k: Annotated[int, typer.Option("--top-k", "-k")] = 5,
    hops: Annotated[
        int, typer.Option("--hops", help="Graph neighbor expansion hops (0 disables).")
    ] = 1,
) -> None:
    """Ask a question grounded in your Obsidian vault with [[wikilink]] citations."""
    _, _, copilot = _build_copilot(vault, persist_dir, provider, model)
    result = copilot.ask(
        question=question,
        top_k=top_k,
        graph_hops=hops,
        tag_filter=tag,
        folder_filter=folder,
    )

    console.print(Panel(Markdown(result.answer), title="ObsidianMind Answer", border_style="magenta"))

    if result.citations:
        cite_table = Table(title="Grounded Vault Citations")
        cite_table.add_column("Wikilink", style="cyan")
        cite_table.add_column("Path", style="dim")
        cite_table.add_column("Source", style="yellow")
        for c in result.citations:
            origin = "Graph Neighbor" if c.via_graph else f"Hybrid (score={c.score:.4f})"
            cite_table.add_row(c.wikilink, c.rel_path, origin)
        console.print(cite_table)


@app.command("suggest-links")
def suggest_links(
    note: Annotated[str, typer.Argument(help="Note title, alias, or relative note key.")],
    vault: VaultOpt = DEFAULT_VAULT,
    persist_dir: DbOpt = DEFAULT_DB,
    provider: ProviderOpt = "local",
    limit: Annotated[int, typer.Option("--limit", "-n")] = 5,
) -> None:
    """Suggest missing [[wikilinks]] and #tags for an Obsidian note."""
    _, _, copilot = _build_copilot(vault, persist_dir, provider, None)
    res = copilot.suggest_links(note, max_suggestions=limit)

    table = Table(title=f"Suggested Links for '{res.source_note}'")
    table.add_column("Wikilink", style="cyan")
    table.add_column("Similarity", style="green")
    table.add_column("Reason")
    for s in res.suggested_links:
        table.add_row(s.wikilink, f"{s.similarity_score:.3f}", s.reason)
    console.print(table)
    if res.suggested_tags:
        console.print(f"[bold magenta]Suggested Tags:[/bold magenta] {' '.join(res.suggested_tags)}")


@app.command()
def synthesize(
    topic: Annotated[
        str, typer.Argument(help="Topic to synthesize into an Obsidian Map of Content (MOC).")
    ],
    vault: VaultOpt = DEFAULT_VAULT,
    persist_dir: DbOpt = DEFAULT_DB,
    provider: ProviderOpt = "local",
    save: Annotated[
        bool, typer.Option("--save", help="Write the generated MOC markdown file into the vault.")
    ] = False,
) -> None:
    """Synthesize a structured Obsidian Map of Content (MOC) note from your vault."""
    _, _, copilot = _build_copilot(vault, persist_dir, provider, None)
    res = copilot.synthesize_moc(topic=topic, save=save)
    console.print(Panel(Markdown(res.markdown), title=res.title, border_style="cyan"))
    if res.saved_path:
        console.print(f"[green]Saved MOC note to:[/green] {res.saved_path}")


@app.command("graph-stats")
def graph_stats(
    vault: VaultOpt = DEFAULT_VAULT,
    persist_dir: DbOpt = DEFAULT_DB,
) -> None:
    """Inspect Obsidian knowledge graph health: hubs, orphan notes, broken links, and tags."""
    _, indexer, _ = _build_copilot(vault, persist_dir, "local", None)
    indexer.ensure_loaded()
    stats = indexer.graph.stats()

    console.print(
        Panel(
            f"[bold]Total Notes:[/bold] {stats.total_notes}   "
            f"[bold]Total Links:[/bold] {stats.total_links}   "
            f"[bold]Orphans:[/bold] {len(stats.orphan_notes)}   "
            f"[bold]Broken Links:[/bold] {len(stats.broken_links)}",
            title="Vault Knowledge Graph Health",
            border_style="magenta",
        )
    )

    if stats.hub_notes:
        hub_table = Table(title="Top Hub Notes (by Degree & PageRank)")
        hub_table.add_column("Note", style="cyan")
        hub_table.add_column("In-Links", justify="right")
        hub_table.add_column("Out-Links", justify="right")
        hub_table.add_column("PageRank", justify="right", style="green")
        for h in stats.hub_notes:
            hub_table.add_row(h.note_key, str(h.in_degree), str(h.out_degree), f"{h.pagerank:.4f}")
        console.print(hub_table)

    if stats.orphan_notes:
        console.print(f"[yellow]Orphan Notes:[/yellow] {', '.join(stats.orphan_notes)}")
    if stats.broken_links:
        broken_str = ", ".join(f"{b.source_note} -> [[{b.target}]]" for b in stats.broken_links)
        console.print(f"[red]Broken Wikilinks:[/red] {broken_str}")


@app.command()
def path(
    source: Annotated[str, typer.Argument(help="Starting note title or key.")],
    target: Annotated[str, typer.Argument(help="Destination note title or key.")],
    vault: VaultOpt = DEFAULT_VAULT,
    persist_dir: DbOpt = DEFAULT_DB,
) -> None:
    """Find the shortest conceptual [[wikilink]] path between two notes."""
    _, indexer, _ = _build_copilot(vault, persist_dir, "local", None)
    indexer.ensure_loaded()
    chain = indexer.graph.shortest_path(source, target)
    if chain:
        console.print(" -> ".join(f"[cyan][[{n}]][/cyan]" for n in chain))
    else:
        console.print("[yellow]No link path connects those notes.[/yellow]")


@app.command()
def serve(
    vault: VaultOpt = DEFAULT_VAULT,
    persist_dir: DbOpt = DEFAULT_DB,
    provider: ProviderOpt = "local",
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8000,
) -> None:
    """Launch the FastAPI REST API and interactive ObsidianMind Web UI."""
    import uvicorn

    from obsidian_mind.api import create_app

    settings = get_settings(
        vault_path=vault,
        persist_dir=persist_dir,
        llm_provider=provider,
        embedding_provider="local" if provider == "local" else provider,
    )
    fastapi_app = create_app(settings)
    uvicorn.run(fastapi_app, host=host, port=port)
