"""Command line: ragshift init | preview | run | recommend | bench."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from ragshift import __version__
from ragshift.config import ConfigError, load_config

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="RAGShift: cut RAG costs without breaking what works.",
)
console = Console(highlight=False, soft_wrap=True)

STARTER = """\
# ragshift.yaml: compare the pipeline you run today (baseline) with a change (candidate).
# The candidate only lists what changes; everything else comes from the baseline.
dataset: {kind: beir, name: scifact}      # or {kind: jsonl, path: ./my_data} or {kind: toy}
baseline:
  chunker:   {strategy: sentence, size: 256, overlap: 32}
  embedder:  {model: sentence-transformers/all-mpnet-base-v2}
  retriever: {kind: faiss, top_k: 10}
candidate:
  chunker:   {strategy: sentence, size: 512, overlap: 64}
  embedder:  {model: BAAI/bge-small-en-v1.5, query_prefix: auto}
  retriever: {top_k: 5}
gate: {metric: ndcg@10, margin: 0.02, confidence: 0.95}
costs: {prices_per_million_tokens: {}}    # empty = local models, cost 0
recommend: {split_seed: 7, held_out: 0.5}
"""

STARTER_TOY = """\
# Offline demo: built-in toy corpus and a hashing embedder (no downloads).
dataset: {kind: toy}
baseline:
  chunker:   {strategy: sentence, size: 64, overlap: 8}
  embedder:  {model: "hash:512"}
  retriever: {kind: hybrid, top_k: 10}
candidate:
  chunker:   {strategy: fixed, size: 12, overlap: 0}
  embedder:  {model: "hash:64"}
  retriever: {top_k: 3}
gate: {metric: ndcg@10, margin: 0.02, n_boot: 2000}
recommend: {split_seed: 7, held_out: 0.5}
"""


def _load(path: Path):
    try:
        return load_config(path)
    except ConfigError as err:
        console.print(f"[red]{err}[/red]")
        raise typer.Exit(2) from None


def _version(value: bool) -> None:
    if value:
        console.print(f"ragshift {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show the version and exit."
    ),
) -> None:
    pass


@app.command()
def init(
    path: Path = typer.Argument(Path("ragshift.yaml"), help="Where to write the config."),
    toy: bool = typer.Option(False, "--toy", help="Write an offline demo config instead."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing file."),
) -> None:
    """Write a starter ragshift.yaml."""
    if path.exists() and not force:
        console.print(f"[red]{path} already exists (use --force to overwrite)[/red]")
        raise typer.Exit(1)
    path.write_text(STARTER_TOY if toy else STARTER, encoding="utf-8")
    console.print(f"Wrote {path}. Next: ragshift preview {path}")


@app.command()
def preview(config: Path = typer.Argument(..., help="Path to ragshift.yaml")) -> None:
    """Label-free: how many questions get different results."""
    from ragshift.api import preview as do_preview
    from ragshift.report import preview_text

    cfg = _load(config)
    pv = do_preview(cfg)
    console.print(preview_text(pv, cfg.candidate.retriever.top_k))


@app.command()
def run(
    config: Path = typer.Argument(..., help="Path to ragshift.yaml"),
    recommend: bool | None = typer.Option(
        None, "--recommend/--no-recommend", help="Override recommend.enabled."
    ),
    out: Path | None = typer.Option(None, "--out", help="Folder for report.md and proof.json."),
) -> None:
    """Preview, shadow, prove, attribute, costs, recommend, report and gate."""
    from ragshift.api import run as do_run
    from ragshift.report import console_text

    cfg = _load(config)
    try:
        result = do_run(cfg, do_recommend=recommend, out_dir=out)
    except ConfigError as err:
        console.print(f"[red]{err}[/red]")
        raise typer.Exit(2) from None
    console.print(console_text(result))
    raise typer.Exit(result.exit_code)


@app.command("recommend")
def recommend_cmd(
    config: Path = typer.Argument(..., help="Path to ragshift.yaml"),
    out: Path | None = typer.Option(None, "--out", help="Folder for report.md and proof.json."),
) -> None:
    """Cheapest setup that passes on held-out questions."""
    from ragshift.api import run as do_run
    from ragshift.costs import human_bytes
    from ragshift.report import describe

    cfg = _load(config)
    result = do_run(cfg, do_recommend=True, out_dir=out)
    rec = result.recommendation
    assert rec is not None
    console.print(
        f"Tuning on {rec.n_tune} questions, held-out check on {rec.n_held}, ranked by {rec.rank_by}"
    )
    for o in rec.options:
        held = f"held-out {o.held_verdict} {o.held_delta:+.3f}" if o.held_verdict else ""
        mark = "->" if o is rec.chosen else "  "
        console.print(
            f"{mark} {o.setup.name:<32} {human_bytes(o.setup.index_bytes):>9}  "
            f"tune {o.tune_verdict:<12} {o.tune_delta:+.3f}  {held}"
        )
    if rec.chosen is not None:
        console.print(f"Recommended: {rec.chosen.setup.name} ({describe(rec.chosen.setup)})")


@app.command()
def bench(
    dataset: str = typer.Option("scifact", help="BEIR dataset name, or 'toy'."),
    embedder: str = typer.Option("BAAI/bge-small-en-v1.5", help="Baseline embedding model."),
    weak_embedder: str = typer.Option(
        "sentence-transformers/paraphrase-MiniLM-L3-v2", help="Model for the weak-embedder fault."
    ),
    max_queries: int | None = typer.Option(None, help="Use only the first N questions."),
    out: Path = typer.Option(Path("bench_results.md"), help="Markdown results file."),
) -> None:
    """Run MigrationBench: planted faults plus a no-op control."""
    from ragshift.bench.migrationbench import bench_markdown, run_bench

    ds = {"kind": "toy"} if dataset == "toy" else {"kind": "beir", "name": dataset}
    rows = run_bench(ds, embedder, weak_embedder, max_queries, progress=console.print)
    md = bench_markdown(rows, dataset)
    out.write_text(md, encoding="utf-8")
    console.print(md)
    console.print(f"Wrote {out}")


if __name__ == "__main__":
    app()
