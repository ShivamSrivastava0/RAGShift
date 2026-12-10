"""Terminal UI: live progress, verdict badges, tables and bars (Rich).

Everything here is presentation. Results come from `ragshift.api`; this module only
draws them. Colour and animation turn off by themselves when output is not a terminal
(CI logs, pipes) or when NO_COLOR is set, and `--quiet` turns progress off entirely.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from rich import box
from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from ragshift import __version__
from ragshift.costs import human_bytes
from ragshift.progress import Reporter
from ragshift.verdict import EXPLAIN

if TYPE_CHECKING:
    from ragshift.api import RunResult
    from ragshift.index import BuildResult
    from ragshift.preview import PreviewResult
    from ragshift.shrink.analysis import ShrinkResult
    from ragshift.tune import TuneResult

THEME = Theme(
    {
        "brand": "bold #7c6cff",
        "muted": "grey50",
        "good": "bold green",
        "bad": "bold red",
        "warn": "bold yellow",
        "info": "cyan",
        "num": "bold",
        "PASS": "bold black on green",
        "WARN": "bold black on yellow",
        "BLOCK": "bold white on red",
        "INCONCLUSIVE": "bold white on magenta",
    }
)
VERDICT_COLOR = {"PASS": "green", "WARN": "yellow", "BLOCK": "red", "INCONCLUSIVE": "magenta"}


def make_console(no_color: bool = False, stderr: bool = False) -> Console:
    stream = sys.stderr if stderr else sys.stdout
    if not stream.isatty() and hasattr(stream, "reconfigure"):
        # redirected on Windows defaults to cp1252, which cannot encode box characters
        stream.reconfigure(encoding="utf-8", errors="replace")
    return Console(
        theme=THEME,
        highlight=False,
        soft_wrap=False,
        no_color=no_color or None,
        stderr=stderr,
    )


def _unicode(console: Console) -> bool:
    return (console.encoding or "").lower().startswith("utf")


# ---- progress -----------------------------------------------------------------------


class _Count(ProgressColumn):
    """`done/total` for measurable jobs; blank for open-ended stages."""

    def render(self, task: Task) -> Text:
        if task.total is None:
            return Text("")
        return Text(f"{int(task.completed):,}/{int(task.total):,}", style="muted")


class LiveReporter(Reporter):
    """Spinner for the current stage, a bar for each long job, a tick per finished stage."""

    def __init__(self, console: Console, enabled: bool = True):
        self.console = console
        self.enabled = enabled and console.is_terminal
        self.plain = enabled and not console.is_terminal  # CI logs: one line per stage
        self._tick = "✓" if _unicode(console) else "+"
        self._progress = Progress(
            SpinnerColumn("dots" if _unicode(console) else "line", style="brand"),
            TextColumn("{task.description}"),
            BarColumn(bar_width=28, style="grey23", complete_style="brand"),
            _Count(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
            transient=True,
        )
        self._stage: int | None = None
        self._stage_text = ""
        self._stage_start = 0.0

    def __enter__(self) -> LiveReporter:
        if self.enabled:
            self._progress.start()
        return self

    def __exit__(self, *exc) -> None:
        self._finish_stage()
        if self.enabled:
            self._progress.stop()

    def _finish_stage(self) -> None:
        if self._stage is None:
            return
        took = time.perf_counter() - self._stage_start
        self._progress.remove_task(self._stage)
        self._progress.console.print(
            f"  [good]{self._tick}[/good] {self._stage_text} [muted]{took:.1f}s[/muted]"
        )
        self._stage = None

    def step(self, message: str) -> None:
        if self.plain:
            self.console.print(f"[muted]- {message}[/muted]")
            return
        if not self.enabled:
            return
        self._finish_stage()
        self._stage_text = message
        self._stage_start = time.perf_counter()
        self._stage = self._progress.add_task(f"[bold]{message}[/bold]", total=None)

    @contextmanager
    def task(self, description: str, total: int) -> Iterator[Callable[[int], None]]:
        if not self.enabled or total <= 0:
            if self.plain and total > 0:
                self.console.print(f"[muted]  {description}: {total} texts[/muted]")
            yield lambda n: None
            return
        tid = self._progress.add_task(f"  {description}", total=total)
        try:
            yield lambda n: self._progress.advance(tid, n)
        finally:
            self._progress.remove_task(tid)


# ---- small pieces -------------------------------------------------------------------


def banner(console: Console, subtitle: str) -> None:
    mark = "◆" if _unicode(console) else "*"
    console.print(
        Text.assemble(
            (f"{mark} RAGShift ", "brand"),
            (f"{__version__}", "muted"),
            ("  ·  " if _unicode(console) else "  -  ", "muted"),
            (subtitle, "bold"),
        )
    )


def badge(verdict: str) -> Text:
    return Text(f" {verdict} ", style=verdict)


def signed(x: float, good_if_positive: bool = True, digits: int = 3) -> Text:
    style = "muted" if abs(x) < 10**-digits else ("good" if (x > 0) == good_if_positive else "bad")
    return Text(f"{x:+.{digits}f}", style=style)


def ci_text(lo: float, hi: float, digits: int = 3) -> Text:
    return Text(f"[{lo:+.{digits}f}, {hi:+.{digits}f}]", style="muted")


def bar(fraction: float, width: int = 20, style: str = "brand", unicode: bool = True) -> Text:
    """A horizontal bar for 0..1 with eighth-block resolution."""
    fraction = max(0.0, min(1.0, fraction))
    if not unicode:
        n = round(fraction * width)
        return Text("#" * n + "." * (width - n), style=style)
    eighths = round(fraction * width * 8)
    full, rest = divmod(eighths, 8)
    partial = " ▏▎▍▌▋▊▉"[rest] if rest else ""
    t = Text("█" * full + partial, style=style)
    t.append(" " * (width - full - (1 if partial else 0)))
    return t


def diverging(value: float, scale: float, width: int = 12, unicode: bool = True) -> Text:
    """A bar growing left (red, negative) or right (green, positive) from a centre line."""
    n = 0 if scale <= 0 else min(width, round(abs(value) / scale * width))
    block, axis = ("█", "│") if unicode else ("#", "|")
    left = (" " * (width - n) + block * n) if value < 0 else " " * width
    right = (block * n + " " * (width - n)) if value > 0 else " " * width
    return Text.assemble((left, "red"), (axis, "muted"), (right, "green"))


def verdict_panel(verdict: str, headline: RenderableType, detail: str) -> Panel:
    body = Group(Text.assemble(badge(verdict), "  ", headline), Text(detail, style="muted"))
    return Panel(body, border_style=VERDICT_COLOR[verdict], box=box.ROUNDED, padding=(0, 1))


# ---- preview ------------------------------------------------------------------------


def render_preview(console: Console, pv: PreviewResult, top_k: int) -> None:
    share = pv.n_changed / pv.n_queries if pv.n_queries else 0.0
    style = "good" if pv.n_changed == 0 else ("warn" if share < 0.5 else "bad")
    console.print(
        Text.assemble(
            ("Preview  ", "bold"),
            (f"{pv.n_changed}/{pv.n_queries}", style),
            f" questions get a different top {top_k}",
            ("   mean overlap ", "muted"),
            (f"{pv.mean_jaccard:.2f}", "num"),
        )
    )
    if pv.most_changed:
        t = Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False, header_style="muted")
        t.add_column("question")
        t.add_column("overlap", justify="right")
        t.add_column("text", overflow="ellipsis", no_wrap=True, max_width=70)
        for r in pv.most_changed:
            t.add_row(r.qid, f"{r.jaccard:.2f}", r.text)
        console.print(t)


# ---- run ----------------------------------------------------------------------------


def render_run(console: Console, r: RunResult) -> None:
    uni = _unicode(console)
    g = r.config.gate
    b, c = r.baseline, r.candidate
    mb, mc = float(r.scores[b.name].mean()), float(r.scores[c.name].mean())
    console.print()
    render_preview(console, r.preview, c.pipeline.retriever.top_k)
    console.print()

    headline = Text.assemble(
        (f"{r.metric} ", "bold"),
        (f"{mb:.3f} → {mc:.3f}  " if uni else f"{mb:.3f} -> {mc:.3f}  ", ""),
        signed(r.diff.mean),
        ("  CI ", "muted"),
        ci_text(r.diff.lo, r.diff.hi),
    )
    detail = (
        f"{EXPLAIN[r.verdict]} · allowed drop {g.margin:.3f} · MDE {r.mde:.3f} · "
        f"{len(r.qids)} questions, {g.confidence:.0%} paired bootstrap"
    )
    console.print(verdict_panel(r.verdict, headline, detail))

    a = r.attribution
    if a.shares:
        n = len(r.shadow.components)
        t = Table(
            title=f"Who caused it  [muted](exact Shapley over {1 << n} setups)[/muted]",
            title_justify="left",
            box=box.SIMPLE_HEAD,
            header_style="muted",
        )
        t.add_column("component")
        t.add_column("share", justify="right")
        t.add_column("", no_wrap=True)
        t.add_column("CI", justify="right")
        scale = max([abs(s.value) for s in a.shares] + [1e-9])
        main = a.main_cause
        for s in sorted(a.shares, key=lambda s: s.value):
            name = Text(s.component, style="bold" if s is main else "")
            if s is main:
                name.append("  ← main cause" if uni else "  <- main cause", style="warn")
            t.add_row(
                name, signed(s.value), diverging(s.value, scale, unicode=uni), ci_text(s.lo, s.hi)
            )
        for it in a.interactions:
            t.add_row(
                Text(f"{it.a} × {it.b}" if uni else f"{it.a} x {it.b}", style="muted"),
                signed(it.value),
                "",
                ci_text(it.lo, it.hi),
            )
        console.print(t)
        if main is None:
            from ragshift.report import NO_CLEAR_CAUSE

            console.print(Text(NO_CLEAR_CAUSE, style="muted"))

    cost = Table(box=box.SIMPLE_HEAD, header_style="muted", title="Cost", title_justify="left")
    cost.add_column("")
    cost.add_column("baseline", justify="right")
    cost.add_column("candidate", justify="right")
    cost.add_column("change", justify="right")

    def pct(new: float | None, old: float | None) -> Text:
        if not new or not old:
            return Text("n/a", style="muted")
        x = (new - old) / old * 100
        return Text(f"{x:+.0f}%", style="good" if x < 0 else ("bad" if x > 0 else "muted"))

    cost.add_row(
        "index memory",
        human_bytes(b.index_bytes),
        human_bytes(c.index_bytes),
        pct(c.index_bytes, b.index_bytes),
    )
    if b.latency_p95_ms is not None and c.latency_p95_ms is not None:
        cost.add_row(
            "p95 latency",
            f"{b.latency_p95_ms:.2f} ms",
            f"{c.latency_p95_ms:.2f} ms",
            pct(c.latency_p95_ms, b.latency_p95_ms),
        )
    if b.embed_cost_usd or c.embed_cost_usd:
        cost.add_row(
            "corpus embedding",
            f"${b.embed_cost_usd:.4f}",
            f"${c.embed_cost_usd:.4f}",
            pct(c.embed_cost_usd, b.embed_cost_usd),
        )
    console.print(cost)
    if b.latency_p95_ms is not None:
        console.print(
            Text(
                "latency: this machine, query embedding + RAGShift's exact search; "
                "compares setups, not databases",
                style="muted",
            )
        )

    from ragshift.report import limit_warnings

    for w in limit_warnings(r):
        console.print(Text(w, style="warn"))

    rec = r.recommendation
    if rec is not None:
        if rec.chosen is None:
            msg = Text("No setup passed on both the tuning and held-out questions.", style="warn")
        elif rec.keeps_baseline:
            msg = Text("Keep the baseline: nothing cheaper passed on both halves.")
        else:
            ch = rec.chosen
            msg = Text.assemble(
                (ch.setup.name, "bold"),
                ("  held-out ", "muted"),
                signed(ch.held_delta),
                " ",
                ci_text(ch.held_lo, ch.held_hi),
                " ",
                badge(ch.held_verdict or "PASS"),
                ("  memory ", "muted"),
                pct(ch.setup.index_bytes, b.index_bytes),
            )
        console.print(
            Panel(
                msg,
                title="[bold]Cheapest safe setup[/bold]",
                title_align="left",
                subtitle=f"[muted]tuned on {rec.n_tune}, checked on {rec.n_held} held-out[/muted]",
                subtitle_align="right",
                border_style="info",
                box=box.ROUNDED,
            )
        )
    if r.out_dir is not None:
        console.print(f"[muted]Report and proof:[/muted] {r.out_dir}")


# ---- shrink -------------------------------------------------------------------------


def _times(ref: int, new: int) -> str:
    from ragshift.costs import ratio

    return f"{ratio(ref, new)} smaller vectors" if new else "-"


def render_shrink(console: Console, r: ShrinkResult) -> None:
    uni = _unicode(console)
    k = r.top_k
    console.print()
    console.print(
        Text.assemble(
            ("Index  ", "bold"),
            (f"{r.n_vectors:,}", "num"),
            " vectors × " if uni else " vectors x ",
            (f"{r.dim}", "num"),
            " dims, float32 ",
            (human_bytes(r.reference_bytes), "num"),
            ("   ", ""),
            (f"{len(r.qids)} questions, top {k}", "muted"),
            ("" if r.has_labels else "   no labels: agreement decides", "warn"),
        )
    )
    if r.queries_note:
        console.print(Text(r.queries_note, style="warn"))
    if r.methods_note:
        console.print(Text(r.methods_note, style="muted"))
    wide = console.width >= 100  # room for the size bar
    roomy = console.width >= 124  # and for the agreement interval
    t = Table(
        box=box.SIMPLE_HEAD, header_style="muted", pad_edge=False, show_edge=False, padding=(0, 1)
    )
    t.add_column("method", no_wrap=True)
    t.add_column("index", justify="right", no_wrap=True)
    if wide:
        t.add_column("", no_wrap=True)
    t.add_column(f"kept@{k}" + (" (CI)" if roomy else ""), justify="right", no_wrap=True)
    if r.has_labels:
        t.add_column(f"{r.metric} change (CI)", justify="right", no_wrap=True)
    timed = r.reference_speed is not None
    if timed:
        t.add_column("speed", justify="right", no_wrap=True)
    t.add_column("verdict", justify="center", no_wrap=True)

    def row(*cells: RenderableType, size: float) -> None:
        if wide:
            cells = (*cells[:2], bar(size, width=16, unicode=uni), *cells[2:])
        t.add_row(*cells)

    ref_cells: list[RenderableType] = [
        Text("  float32", style="muted"),
        human_bytes(r.reference_bytes),
        Text("1.00", style="muted"),
    ]
    if r.has_labels:
        ref_cells.append(Text("-", style="muted"))
    if timed:
        assert r.reference_speed is not None
        ref_cells.append(Text("1x", style="muted"))
    row(*ref_cells, Text("reference", style="muted"), size=1.0)
    for m in r.methods:
        chosen = m is r.chosen
        mark = ("★ " if uni else "> ") if chosen else "  "
        a = m.agreement_ci
        cells: list[RenderableType] = [
            Text(mark + m.spec, style="good" if chosen else "bold"),
            human_bytes(m.memory_bytes),
            Text.assemble(
                (f"{a.mean:.2f}", "num"), (f" [{a.lo:.2f}, {a.hi:.2f}]" if roomy else "", "muted")
            ),
        ]
        if r.has_labels:
            assert m.diff is not None
            cells.append(
                Text.assemble(signed(m.diff.mean), " ", ci_text(m.diff.lo, m.diff.hi, digits=2))
            )
        if timed:
            cells.append(_speed_cell(r.speedup(m)))
        cells.append(badge(m.verdict))
        row(*cells, size=m.memory_bytes / r.reference_bytes if r.reference_bytes else 0.0)
    console.print(t)
    if r.speed_note:
        console.print(Text(r.speed_note, style="muted"))
    elif timed:
        assert r.reference_speed is not None
        console.print(
            Text(
                f"speed = float32 time ({_ms(r.reference_speed.ms_per_query)}/query) / method "
                f"time; FAISS exact search, 1 thread, median of {r.reference_speed.n_queries} "
                "single queries, this machine",
                style="muted",
            )
        )
    console.print(_shrink_summary(r, uni))


def _ms(ms: float) -> str:
    return f"{ms:.2f} ms" if ms < 10 else f"{ms:.0f} ms"


def _speed_cell(x: float | None) -> Text:
    if x is None:
        return Text("-", style="muted")
    if x >= 1.0:
        return Text(f"{x:.1f}x" if x < 10 else f"{x:.0f}x", style="good")
    return Text(f"{x:.2f}x", style="warn")


def _shrink_summary(r: ShrinkResult, uni: bool) -> Panel:
    ch = r.chosen
    if ch is None:
        return Panel(
            Text(
                "No compression passed. Keep float32, or relax shrink.min_agreement / "
                "gate.margin if the drop shown is acceptable.",
                style="warn",
            ),
            title="[bold]Recommendation[/bold]",
            title_align="left",
            border_style="yellow",
            box=box.ROUNDED,
        )
    arrow = "→" if uni else "->"
    lines: list[RenderableType] = [
        Text.assemble(
            ("Ship ", ""),
            (ch.spec, "good"),
            ": ",
            (_times(r.reference_bytes, ch.memory_bytes), "bold"),
            (f"  ({human_bytes(r.reference_bytes)} {arrow} {human_bytes(ch.memory_bytes)})", ""),
        )
    ]
    quality = Text.assemble(
        ("kept ", "muted"),
        (f"{ch.agreement_ci.mean:.0%}", "num"),
        (f" of the float32 top-{r.top_k}", "muted"),
    )
    if ch.diff is not None:
        quality.append_text(Text.assemble(("  ·  " if uni else "  -  ", "muted"), (r.metric or "")))
        quality.append(" ")
        quality.append_text(signed(ch.diff.mean))
        quality.append(" ")
        quality.append_text(ci_text(ch.diff.lo, ch.diff.hi))
    lines.append(quality)
    if ch.method.rescore:
        lines.append(
            Text(
                f"int8 codes for re-scoring live on disk ({human_bytes(ch.disk_bytes)} total "
                "stored); memory holds only the bits.",
                style="muted",
            )
        )
    price = r.config.shrink.price_per_gb_month
    saving = r.monthly_saving()
    if saving is not None and saving >= 0.01:
        lines.append(
            Text.assemble(
                ("Saves ", ""),
                (f"${saving:,.2f}/month", "good"),
                (f" of memory at ${price}/GB-month", "muted"),
            )
        )
    proj = r.projected(ch.method)
    if proj is not None:
        at_scale = Text.assemble(
            (f"At {r.config.shrink.project_vectors:,} vectors: ", "muted"),
            (f"{human_bytes(proj[0])} {arrow} {human_bytes(proj[1])}", "bold"),
        )
        big = r.projected_monthly_saving()
        if big is not None:
            at_scale.append_text(
                Text.assemble(
                    ", saves ",
                    (f"${big:,.2f}/month", "good"),
                    (f" of memory at ${price}/GB-month", "muted"),
                )
            )
        lines.append(at_scale)
        extra = r.projected_disk_extra(ch.method)
        if extra:
            lines.append(Text(f"plus {human_bytes(extra)} of int8 codes on disk", style="muted"))
    from ragshift.shrink.report import SIZE_SCOPE

    lines.append(Text(SIZE_SCOPE, style="muted"))
    return Panel(
        Group(*lines),
        title="[bold]Recommendation[/bold]",
        title_align="left",
        border_style="green",
        box=box.ROUNDED,
    )


# ---- tune / build / search ----------------------------------------------------------


def render_tune(console: Console, r: TuneResult, rows: int = 12) -> None:
    from ragshift.tune_report import change_text

    uni = _unicode(console)
    console.print()
    console.print(
        Text.assemble(
            ("Tried ", "bold"),
            (f"{len(r.setups)}", "num"),
            " setups on ",
            (r.dataset_name, "bold"),
            (
                f"   picked on {r.n_tune} questions, checked on {r.n_held} held-out",
                "muted",
            ),
        )
    )
    top = max(s.tune_mean for s in r.setups) or 1.0
    biggest = max(s.index_bytes for s in r.setups) or 1
    t = Table(
        box=box.SIMPLE_HEAD, header_style="muted", pad_edge=False, show_edge=False, padding=(0, 1)
    )
    t.add_column("", no_wrap=True)
    t.add_column("setup")
    t.add_column("index", justify="right", no_wrap=True)
    t.add_column("", no_wrap=True)
    t.add_column(r.metric, justify="right", no_wrap=True)
    t.add_column(
        "vs best (CI)" if console.width >= 110 else "vs best", justify="right", no_wrap=True
    )
    shown = r.setups[:rows]
    for extra in (r.pick, r.baseline):
        if extra not in shown:
            shown.append(extra)
    for s in shown:
        mark = "*" if s is r.pick else ("·" if uni else "-") if s.as_good_as_best else ""
        name = Text(s.name, style="bold" if s is r.pick else "")
        if s.is_baseline:
            name.append("  today", style="muted")
        v = s.vs_best
        if v is None or s is r.best:
            vs: RenderableType = Text("best", style="good")
        elif console.width >= 110:
            vs = Text.assemble(signed(v.mean), " ", ci_text(v.lo, v.hi))
        else:
            vs = signed(v.mean)
        t.add_row(
            Text(mark, style="good"),
            name,
            human_bytes(s.index_bytes),
            bar(s.index_bytes / biggest, width=10, style="muted", unicode=uni),
            Text(f"{s.tune_mean:.3f}", style="num" if s.tune_mean >= top - 1e-12 else ""),
            vs,
        )
    console.print(t)
    hidden = len(r.setups) - rows
    if hidden > 0:
        console.print(Text(f"... and {hidden} more in report.md", style="muted"))
    console.print(
        Text(
            f"* the pick: smallest setup not measurably worse than the best "
            f"(interval above -{r.config.gate.margin})",
            style="muted",
        )
    )
    detail = (
        f"Pick vs today on {r.n_held} held-out questions: {r.held.mean:+.3f} "
        f"[{r.held.lo:+.3f}, {r.held.hi:+.3f}], MDE {r.held_mde:.3f}. "
        f"Tuning said {r.pick.tune_mean:.3f}, held-out says {r.pick.held_mean:.3f}."
    )
    if r.switches:
        head: RenderableType = Text.assemble(
            ("Use ", "bold"), (r.chosen.name, "bold"), ("  ", ""), (change_text(r), "")
        )
    elif r.pick.is_baseline:
        head = Text("Keep your current setup: nothing tried was smaller and as good.", style="bold")
    else:
        head = Text.assemble(
            ("Keep your current setup: ", "bold"),
            (f"the pick ({r.pick.name}) did not hold up on held-out questions.", ""),
        )
    console.print(verdict_panel(r.held_verdict, head, detail))


def render_build(console: Console, b: BuildResult) -> None:
    from ragshift.costs import ratio

    console.print()
    smaller = (
        f"  ({ratio(b.float32_bytes, b.memory_bytes)} smaller than float32)"
        if b.memory_bytes and b.memory_bytes < b.float32_bytes
        else ""
    )
    console.print(
        Text.assemble(
            ("Built ", "bold"),
            (str(b.out_dir), "num"),
            "  ",
            (f"{b.n_docs:,}", "num"),
            " documents, ",
            (f"{b.n_chunks:,}", "num"),
            " chunks, ",
            (b.compression, "bold"),
            ", ",
            (human_bytes(b.memory_bytes), "num"),
            (smaller, "muted"),
        )
    )
    console.print(Text("Search it:", style="muted"))
    console.print(f'  ragshift search {b.out_dir} "your question"')
    snippet = f"Index.load(r'{b.out_dir}').search('your question')"
    console.print(
        f'  python -c "from ragshift import Index; print({snippet})"',
        highlight=False,
        soft_wrap=True,
    )


def render_hits(console: Console, query: str, hits: list) -> None:
    console.print(Text.assemble(("Q ", "brand"), (query, "bold")))
    t = Table(box=box.SIMPLE_HEAD, header_style="muted", pad_edge=False, show_edge=False)
    t.add_column("#", justify="right", no_wrap=True)
    t.add_column("doc", no_wrap=True)
    t.add_column("score", justify="right", no_wrap=True)
    t.add_column("best chunk")
    for i, h in enumerate(hits, start=1):
        text = h.text if len(h.text) <= 160 else h.text[:157] + "..."
        t.add_row(str(i), h.doc_id, f"{h.score:.3f}", Text(text, style="muted"))
    console.print(t)
