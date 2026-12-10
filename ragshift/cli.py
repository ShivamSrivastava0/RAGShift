"""Command line: ragshift init | tune | build | search | shrink | run | preview | recommend |
verify | bench | doctor.

Exit codes: 0 success or a passing gate; 1 the gate failed (verdict in gate.fail_on, or
no compression passed); 2 invalid config or missing dependency; 130 interrupted.
"""

from __future__ import annotations

import importlib.util
import platform
import sys
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from ragshift import __version__
from ragshift.config import ConfigError, RagShiftConfig, load_config
from ragshift.data import DatasetError
from ragshift.ui import LiveReporter, banner, make_console

T = TypeVar("T")

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode="rich",
    help=(
        "[bold]RAGShift[/bold]: find the best retrieval setup for your data, prove it, and "
        "build it. Tune models, chunking, top-k and compression; gate every change in CI."
    ),
)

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
# `ragshift shrink` compresses the baseline's vectors and checks what that costs.
shrink:
  methods: [float16, int8, binary+rescore, binary]   # also dims:256, dims:256+int8, ...
  min_agreement: 0.9          # label-free gate: keep >= 90% of the float32 top-k
  # price_per_gb_month: 0.25  # your vector-store price, for a $/month line
  # project_vectors: 100000000
# `ragshift tune` tries every combination and keeps the best one that holds up on
# held-out questions (needs labels). An empty list keeps the baseline's value.
tune:
  embedders:   [{model: BAAI/bge-small-en-v1.5}, {model: BAAI/bge-base-en-v1.5}]
  chunkers:    [{size: 256, overlap: 32}, {size: 512, overlap: 64}]
  retrievers:  [{kind: faiss}, {kind: hybrid}]
  compression: [float32, int8, binary+rescore]
build: {compression: float32, out: ragshift-index}   # tune's tuned.yaml fills these in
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
shrink: {methods: [float16, int8, binary+rescore, binary], project_vectors: 10000000}
tune:
  chunkers:    [{size: 32, overlap: 0}, {size: 64, overlap: 8}]
  embedders:   [{model: "hash:128"}, {model: "hash:512"}]
  retrievers:  [{kind: faiss}, {kind: hybrid}, {kind: bm25}]
  compression: [float32, int8, binary+rescore]
"""


@dataclass
class State:
    console: Console
    quiet: bool = False


state = State(make_console())


def _fail(message: str, code: int, hint: str | None = None) -> typer.Exit:
    # messages carry text such as "ragshift[models]" that Rich would read as markup
    body = f"[bad]{escape(message)}[/bad]" + (f"\n[muted]{escape(hint)}[/muted]" if hint else "")
    Console(stderr=True, highlight=False).print(
        Panel(body, border_style="red", title="error", title_align="left")
    )
    return typer.Exit(code)


def _load(path: Path) -> RagShiftConfig:
    if not path.exists():
        raise _fail(
            f"config file not found: {path}", 2, "Write a starter one with `ragshift init`."
        )
    try:
        return load_config(path)
    except ConfigError as err:
        raise _fail(str(err), 2, "Compare the field names with `ragshift init`.") from None


def _guarded(work: Callable[[], T]) -> T:
    """Run one command's work and turn expected failures into clean messages."""
    try:
        return work()
    except ConfigError as err:
        raise _fail(str(err), 2) from None
    except (DatasetError, FileNotFoundError) as err:
        raise _fail(str(err), 2, "Check the dataset files or dataset.name.") from None
    except (urllib.error.URLError, TimeoutError) as err:
        raise _fail(f"download failed: {err}", 2, "Check the network and retry.") from None
    except RuntimeError as err:
        if "sentence-transformers" in str(err):
            raise _fail(str(err), 2) from None
        raise
    except KeyboardInterrupt:
        raise _fail("Interrupted. Cached work is kept; rerun to resume.", 130) from None


def _version(value: bool) -> None:
    if value:
        print(f"ragshift {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show the version and exit."
    ),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="No progress animation."),
    no_color: bool = typer.Option(False, "--no-color", help="Plain output (also: NO_COLOR=1)."),
) -> None:
    state.console = make_console(no_color=no_color)
    state.quiet = quiet


@app.command()
def init(
    path: Path = typer.Argument(Path("ragshift.yaml"), help="Where to write the config."),
    toy: bool = typer.Option(False, "--toy", help="Write an offline demo config instead."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing file."),
) -> None:
    """Write a starter [bold]ragshift.yaml[/bold]."""
    if path.exists() and not force:
        raise _fail(f"{path} already exists", 1, "Use --force to overwrite it.")
    path.write_text(STARTER_TOY if toy else STARTER, encoding="utf-8")
    c = state.console
    c.print(f"[good]Wrote {path}[/good]")
    c.print(f"[muted]Next:[/muted] ragshift tune {path}   [muted]or[/muted] ragshift shrink {path}")


@app.command()
def shrink(
    config: Path | None = typer.Argument(
        None, help="Path to ragshift.yaml (uses the baseline). Optional with --vectors."
    ),
    methods: str | None = typer.Option(
        None, "--methods", "-m", help="Comma-separated, e.g. int8,binary+rescore,dims:256+int8"
    ),
    vectors: Path | None = typer.Option(
        None, "--vectors", help="Document vectors (.npy/.npz) exported from any model or DB."
    ),
    queries: Path | None = typer.Option(
        None, "--queries", help="With --vectors: vectors of real logged queries (.npy/.npz)."
    ),
    top_k: int = typer.Option(10, "--top-k", "-k", min=1, help="With --vectors: results kept."),
    out: Path | None = typer.Option(None, "--out", help="Folder for report.md and proof.json."),
    json_out: bool = typer.Option(False, "--json", help="Print proof.json to stdout instead."),
) -> None:
    """How small can the index get? Tries each compression and checks what it costs."""
    from ragshift.api import shrink as do_shrink
    from ragshift.api import shrink_vectors as do_shrink_vectors
    from ragshift.shrink.vectors import default_config
    from ragshift.ui import render_shrink

    if vectors is None and config is None:
        raise _fail(
            "give a config (ragshift shrink ragshift.yaml) or vectors (--vectors docs.npy)", 2
        )
    if queries is not None and vectors is None:
        raise _fail("--queries needs --vectors", 2)
    cfg = _load(config) if config is not None else default_config()
    specs = [m.strip() for m in methods.split(",") if m.strip()] if methods else None
    if specs is not None:
        cfg = _load_override(cfg, specs)
    c = state.console
    if not json_out:
        banner(c, "shrink")
    with LiveReporter(c, enabled=not (state.quiet or json_out)) as rep:
        if vectors is not None:
            from ragshift.shrink.vectors import load_vectors

            def work():
                docs = load_vectors(vectors)
                qv = load_vectors(queries) if queries is not None else None
                return do_shrink_vectors(
                    docs,
                    qv,
                    cfg,
                    top_k=top_k,
                    name=vectors.name,
                    write=True,
                    out_dir=out,
                    reporter=rep,
                )

            result = _guarded(work)
        else:
            result = _guarded(lambda: do_shrink(cfg, out_dir=out, reporter=rep))
    if json_out:
        _print_json(result.out_dir / "proof.json" if result.out_dir else None)
    else:
        render_shrink(c, result)
        c.print(f"[muted]Report and proof:[/muted] {result.out_dir}")
    raise typer.Exit(0 if result.chosen is not None else 1)


@app.command()
def tune(
    config: Path = typer.Argument(..., help="Path to ragshift.yaml with a tune: section."),
    out: Path | None = typer.Option(
        None, "--out", help="Folder for report.md, proof.json and tuned.yaml."
    ),
    json_out: bool = typer.Option(False, "--json", help="Print proof.json to stdout instead."),
) -> None:
    """Find the best setup: try every combination in tune:, check the pick on held-out data."""
    from ragshift.api import tune as do_tune
    from ragshift.ui import render_tune

    cfg = _load(config)
    c = state.console
    if not json_out:
        banner(c, "tune")
    with LiveReporter(c, enabled=not (state.quiet or json_out)) as rep:
        result = _guarded(lambda: do_tune(cfg, out_dir=out, reporter=rep))
    if json_out:
        _print_json(result.out_dir / "proof.json" if result.out_dir else None)
        return
    render_tune(c, result)
    c.print(f"[muted]Report, proof and tuned.yaml:[/muted] {result.out_dir}")
    c.print(f"[muted]Next:[/muted] ragshift build {result.out_dir / 'tuned.yaml'}")


@app.command()
def build(
    config: Path = typer.Argument(..., help="ragshift.yaml or a tuned.yaml; builds the baseline."),
    out: Path | None = typer.Option(None, "--out", help="Index folder (default: build.out)."),
    compression: str | None = typer.Option(
        None, "--compression", "-c", help="Override build.compression, e.g. int8 or binary+rescore."
    ),
) -> None:
    """Build the pipeline as a searchable index folder: chunks, compressed vectors, manifest."""
    from ragshift.api import build as do_build
    from ragshift.shrink.methods import SpecError, parse_method
    from ragshift.ui import render_build

    if compression is not None:
        try:
            parse_method(compression)
        except SpecError as err:
            raise _fail(f"--compression: {err}", 2) from None
    cfg = _load(config)
    c = state.console
    banner(c, "build")
    with LiveReporter(c, enabled=not state.quiet) as rep:
        result = _guarded(lambda: do_build(cfg, out, compression=compression, reporter=rep))
    render_build(c, result)


@app.command()
def search(
    index: Path = typer.Argument(..., help="An index folder from `ragshift build`."),
    query: str = typer.Argument(..., help="The question."),
    k: int | None = typer.Option(
        None, "-k", "--top-k", min=1, help="Results (default: the tested top_k)."
    ),
    json_out: bool = typer.Option(False, "--json", help="Print results as JSON."),
) -> None:
    """Search a built index."""
    import json

    from ragshift.index import Index, IndexLoadError
    from ragshift.ui import render_hits

    try:
        idx = _guarded(lambda: Index.load(index))
    except IndexLoadError as err:
        raise _fail(str(err), 2, "Rebuild it with `ragshift build`.") from None
    hits = _guarded(lambda: idx.search(query, k=k))
    if json_out:
        sys.stdout.write(
            json.dumps([h.as_dict() for h in hits], ensure_ascii=False, indent=2) + "\n"
        )
        return
    render_hits(state.console, query, hits)


@app.command()
def preview(config: Path = typer.Argument(..., help="Path to ragshift.yaml")) -> None:
    """Label-free: how many questions get different results."""
    from ragshift.api import preview as do_preview
    from ragshift.ui import render_preview

    cfg = _load(config)
    c = state.console
    banner(c, "preview")
    with LiveReporter(c, enabled=not state.quiet) as rep:
        pv = _guarded(lambda: do_preview(cfg, reporter=rep))
    render_preview(c, pv, cfg.candidate.retriever.top_k)


@app.command()
def run(
    config: Path = typer.Argument(..., help="Path to ragshift.yaml"),
    recommend: bool | None = typer.Option(
        None, "--recommend/--no-recommend", help="Override recommend.enabled."
    ),
    out: Path | None = typer.Option(None, "--out", help="Folder for report.md and proof.json."),
    json_out: bool = typer.Option(False, "--json", help="Print proof.json to stdout instead."),
) -> None:
    """Is the change safe? Verdict, blame, cost and the cheapest safe setup."""
    from ragshift.api import run as do_run
    from ragshift.ui import render_run

    cfg = _load(config)
    c = state.console
    if not json_out:
        banner(c, "migration check")
    with LiveReporter(c, enabled=not (state.quiet or json_out)) as rep:
        result = _guarded(lambda: do_run(cfg, do_recommend=recommend, out_dir=out, reporter=rep))
    if json_out:
        _print_json(result.out_dir / "proof.json" if result.out_dir else None)
    else:
        render_run(c, result)
    raise typer.Exit(result.exit_code)


@app.command("recommend")
def recommend_cmd(
    config: Path = typer.Argument(..., help="Path to ragshift.yaml"),
    out: Path | None = typer.Option(None, "--out", help="Folder for report.md and proof.json."),
) -> None:
    """Every option the recommender weighed, cheapest first."""
    from ragshift.api import run as do_run
    from ragshift.report import describe
    from ragshift.ui import badge, signed

    cfg = _load(config)
    c = state.console
    banner(c, "recommend")
    with LiveReporter(c, enabled=not state.quiet) as rep:
        result = _guarded(lambda: do_run(cfg, do_recommend=True, out_dir=out, reporter=rep))
    rec = result.recommendation
    assert rec is not None
    from ragshift.costs import human_bytes

    t = Table(
        title=f"Ranked by {rec.rank_by}; tuned on {rec.n_tune}, checked on {rec.n_held} held-out",
        title_justify="left",
        header_style="muted",
    )
    for col in ("", "setup", "index", "tuning", "", "held-out", ""):
        t.add_column(col)
    for o in rec.options:
        held = [signed(o.held_delta), badge(o.held_verdict)] if o.held_verdict else ["", ""]
        t.add_row(
            "[good]*[/good]" if o is rec.chosen else "",
            o.setup.name,
            human_bytes(o.setup.index_bytes),
            signed(o.tune_delta),
            badge(o.tune_verdict),
            *held,
        )
    c.print(t)
    if rec.chosen is not None:
        c.print(f"[good]Recommended:[/good] {rec.chosen.setup.name} ({describe(rec.chosen.setup)})")


@app.command()
def verify(
    proof: Path = typer.Argument(..., help="A proof.json from run, shrink or tune."),
) -> None:
    """Check that a proof.json was not edited after it was written."""
    from ragshift.proofcheck import verify_proof

    try:
        check = verify_proof(proof)
    except (OSError, ValueError) as err:
        raise _fail(f"cannot read {proof}: {err}", 2) from None
    c = state.console
    if check.ok:
        c.print(
            f"[good]intact[/good]  {check.kind} proof, {check.verdict}  "
            f"[muted]{check.actual[:16]}[/muted]"
        )
        return
    c.print(
        f"[bad]modified[/bad]  stored hash {(check.claimed or 'missing')[:16]} "
        f"!= recomputed {check.actual[:16]}"
    )
    raise typer.Exit(1)


def _load_override(cfg: RagShiftConfig, specs: list[str]) -> RagShiftConfig:
    from ragshift.config import parse_config
    from ragshift.shrink.methods import SpecError, parse_method

    for spec in specs:  # a typo in --methods should point at the option, not the file
        try:
            parse_method(spec)
        except SpecError as err:
            raise _fail(f"--methods: {err}", 2) from None
    data = cfg.model_dump()
    data["shrink"]["methods"] = specs
    try:
        return parse_config(data, source="--methods")
    except ConfigError as err:
        raise _fail(str(err), 2) from None


def _print_json(path: Path | None) -> None:
    if path is None or not path.exists():
        raise _fail("no proof.json was written", 2)
    sys.stdout.write(path.read_text(encoding="utf-8") + "\n")


@app.command()
def bench(
    suite: str = typer.Option(
        "migration",
        help="migration (planted faults), shrink (verdicts), tune (held-out picks) or speed.",
    ),
    dataset: str = typer.Option(
        "scifact", help="BEIR dataset name(s), comma-separated for shrink; or 'toy'."
    ),
    embedder: str = typer.Option(
        "BAAI/bge-small-en-v1.5", help="Baseline embedding model(s), comma-separated for shrink."
    ),
    weak_embedder: str = typer.Option(
        "sentence-transformers/paraphrase-MiniLM-L3-v2", help="Model for the weak-embedder fault."
    ),
    max_queries: int | None = typer.Option(None, help="Use only the first N questions."),
    sizes: str = typer.Option("100000,1000000", help="speed: index sizes, comma-separated."),
    out: Path = typer.Option(Path("bench_results.md"), help="Markdown results file."),
) -> None:
    """Benchmarks: [bold]migration[/bold] (planted faults), [bold]shrink[/bold] (label-free
    vs labelled verdicts), [bold]tune[/bold] (do picks hold on held-out questions) or
    [bold]speed[/bold] (search time per method)."""
    c = state.console
    if suite == "migration":
        from ragshift.bench.migrationbench import bench_markdown, run_bench

        banner(c, f"MigrationBench on {dataset}")
        ds = {"kind": "toy"} if dataset == "toy" else {"kind": "beir", "name": dataset}
        with LiveReporter(c, enabled=not state.quiet) as rep:
            rows = _guarded(
                lambda: run_bench(ds, embedder, weak_embedder, max_queries, reporter=rep)
            )
        md = bench_markdown(rows, dataset)
    elif suite == "shrink":
        from ragshift.bench.shrinkbench import run_shrinkbench, shrinkbench_markdown

        names = tuple(d.strip() for d in dataset.split(",") if d.strip())
        models = tuple(m.strip() for m in embedder.split(",") if m.strip())
        banner(c, f"ShrinkBench on {', '.join(names)}")
        with LiveReporter(c, enabled=not state.quiet) as rep:
            srows = _guarded(
                lambda: run_shrinkbench(names, models, max_queries=max_queries, reporter=rep)
            )
        md = shrinkbench_markdown(srows, models)
    elif suite == "tune":
        from ragshift.bench.tunebench import run_tunebench, tunebench_markdown

        names = tuple(d.strip() for d in dataset.split(",") if d.strip())
        banner(c, f"TuneBench on {', '.join(names)}")
        with LiveReporter(c, enabled=not state.quiet) as rep:
            trows = _guarded(lambda: run_tunebench(names, reporter=rep))
        md = tunebench_markdown(trows)
    elif suite == "speed":
        from ragshift.bench.shrinkbench import run_speedbench, speedbench_markdown

        try:
            ns = tuple(int(x) for x in sizes.split(",") if x.strip())
        except ValueError:
            raise _fail(f"--sizes must be whole numbers, got {sizes!r}", 2) from None
        banner(c, "Search speed")
        with LiveReporter(c, enabled=not state.quiet) as rep:
            try:
                prow = run_speedbench(ns, reporter=rep)
            except RuntimeError as err:
                raise _fail(str(err), 2) from None
        md = speedbench_markdown(prow)
    else:
        raise _fail(f"unknown suite {suite!r}", 2, "Use --suite migration, shrink, tune or speed.")
    out.write_text(md, encoding="utf-8")
    c.print(md)
    c.print(f"[muted]Wrote {out}[/muted]")


def _device_row() -> str:
    """Which device embeds, and a fix when an NVIDIA GPU sits unused under CPU-only torch."""
    import shutil

    import torch

    if torch.cuda.is_available():
        return f"[good]GPU: {torch.cuda.get_device_name(0)}[/good]"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "[good]GPU: Apple MPS[/good]"
    if shutil.which("nvidia-smi") and "+cpu" in torch.__version__:
        return (
            "[warn]CPU only, but an NVIDIA GPU is present: this PyTorch build cannot use it. "
            "Install a CUDA build (see pytorch.org/get-started) to embed many times faster."
            "[/warn]"
        )
    return f"CPU ({torch.get_num_threads()} threads)"


@app.command()
def doctor() -> None:
    """Check the environment: Python, models, GPU, FAISS, TLS and caches."""
    import ssl

    from ragshift.data import data_home

    c = state.console
    banner(c, "doctor")
    t = Table(show_header=False, box=None, pad_edge=False)
    t.add_column(style="muted")
    t.add_column()

    def ok(flag: bool, yes: str, no: str) -> str:
        # escape: "ragshift[models]" would otherwise be read as a style tag and vanish
        return f"[good]{escape(yes)}[/good]" if flag else f"[warn]{escape(no)}[/warn]"

    t.add_row("python", escape(f"{platform.python_version()} ({sys.executable})"))
    t.add_row("platform", platform.platform())
    has_st = importlib.util.find_spec("sentence_transformers") is not None
    t.add_row(
        "real models",
        ok(
            has_st,
            "sentence-transformers installed",
            "not installed: pip install 'ragshift[models]'",
        ),
    )
    if has_st:
        t.add_row("embedding device", _device_row())
    has_faiss = importlib.util.find_spec("faiss") is not None
    t.add_row(
        "search speed",
        ok(has_faiss, "FAISS installed", "not measured: pip install 'ragshift[speed]'"),
    )
    has_ts = importlib.util.find_spec("truststore") is not None
    t.add_row(
        "TLS trust",
        ok(has_ts, "OS trust store (truststore)", f"Python default ({ssl.OPENSSL_VERSION})"),
    )
    t.add_row("dataset cache", str(data_home()))
    cache = Path(".ragshift")
    size = sum(f.stat().st_size for f in cache.rglob("*") if f.is_file()) if cache.exists() else 0
    from ragshift.costs import human_bytes

    t.add_row("run cache", f"{cache.resolve()} ({human_bytes(size)})")
    c.print(t)


if __name__ == "__main__":
    app()
