"""Console text, a Markdown report ready for a pull-request comment, and proof.json."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

from ragshift.costs import human_bytes
from ragshift.engine import SetupResult
from ragshift.env import environment, models
from ragshift.hashing import stable_hash
from ragshift.verdict import EXPLAIN

if TYPE_CHECKING:
    from ragshift.api import RunResult
    from ragshift.preview import PreviewResult


NO_CLEAR_CAUSE = "No component's effect is distinguishable from noise: every interval includes 0."


def limit_warnings(r: RunResult) -> list[str]:
    """One line per setup whose chunks exceed its model's token limit."""
    out = []
    for s in (r.shadow.setups[m] for m in sorted(r.shadow.setups)):
        if s.over_limit and s.token_limit and s.pipeline.embedder is not None:
            out.append(
                f"{s.name}: {s.over_limit:,} of {s.n_chunks:,} chunks "
                f"({s.over_limit / s.n_chunks:.0%}) are longer than {s.pipeline.embedder.model}'s "
                f"{s.token_limit}-token limit; the model reads only their first "
                f"{s.token_limit} tokens."
            )
    return out


def _pct(new: float, old: float) -> str:
    if old == 0:
        return "n/a"
    return f"{(new - old) / old * 100:+.0f}%"


def _ms(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f} ms"


def describe(s: SetupResult) -> str:
    p = s.pipeline
    parts = [f"{p.chunker.strategy} {p.chunker.size}/{p.chunker.overlap}"]
    if p.retriever.kind != "bm25" and p.embedder is not None:
        parts.append(p.embedder.model)
    parts.append(f"{p.retriever.kind} top_k {p.retriever.top_k}")
    return ", ".join(parts)


def preview_text(pv: PreviewResult, top_k: int | None = None) -> str:
    k = f" top {top_k}" if top_k else " results"
    lines = [
        f"Preview: {pv.n_changed} of {pv.n_queries} questions get a different{k} "
        f"(mean overlap {pv.mean_jaccard:.2f})"
    ]
    for r in pv.most_changed:
        lines.append(f"  {r.qid}  overlap {r.jaccard:.2f}  {r.text[:70]}")
    return "\n".join(lines)


def console_text(r: RunResult) -> str:
    g = r.config.gate
    b, c = r.baseline, r.candidate
    mb, mc = float(r.scores[b.name].mean()), float(r.scores[c.name].mean())
    lines = [
        f"Dataset: {r.dataset.name}  ({len(r.dataset.corpus)} documents, {len(r.qids)} questions)",
        preview_text(r.preview, c.pipeline.retriever.top_k),
        "",
        f"{r.metric:<10} baseline {mb:.3f} -> candidate {mc:.3f}   change {r.diff.mean:+.3f}",
        f"{g.confidence:.0%} CI (paired bootstrap) [{r.diff.lo:+.3f}, {r.diff.hi:+.3f}]   "
        f"allowed drop {g.margin:.3f}   MDE {r.mde:.3f}",
        f"Verdict: {r.verdict}   ({EXPLAIN[r.verdict]})",
    ]
    a = r.attribution
    if a.shares:
        n = len(r.shadow.components)
        lines += ["", f"Blame (Shapley, exact over {1 << n} setups)"]
        main = a.main_cause
        for s in sorted(a.shares, key=lambda s: s.value):
            tag = "  <- main cause" if main is s else ""
            lines.append(f"  {s.component:<10} {s.value:+.3f}  CI [{s.lo:+.3f}, {s.hi:+.3f}]{tag}")
        if main is None:
            lines.append(f"  {NO_CLEAR_CAUSE}")
        for t in a.interactions:
            lines.append(
                f"  interaction {t.a} x {t.b}  {t.value:+.3f}  CI [{t.lo:+.3f}, {t.hi:+.3f}]"
            )
    else:
        lines += ["", "No component changed between baseline and candidate."]
    lines += [
        "",
        f"Cost   index memory {human_bytes(b.index_bytes)} -> {human_bytes(c.index_bytes)} "
        f"({_pct(c.index_bytes, b.index_bytes)})   "
        f"p95 latency {_ms(b.latency_p95_ms)} -> {_ms(c.latency_p95_ms)}"
        + (
            f" ({_pct(c.latency_p95_ms, b.latency_p95_ms)})"
            if b.latency_p95_ms and c.latency_p95_ms
            else ""
        ),
    ]
    if b.embed_cost_usd or c.embed_cost_usd:
        lines.append(
            f"       corpus embedding cost ${b.embed_cost_usd:.4f} -> ${c.embed_cost_usd:.4f}"
        )
    rec = r.recommendation
    if rec is not None:
        if rec.chosen is None:
            lines.append("Cheapest safe setup: none passed on both halves")
        elif rec.keeps_baseline:
            lines.append("Cheapest safe setup: keep the baseline (nothing cheaper passed)")
        else:
            ch = rec.chosen
            lines += [
                f"Cheapest safe setup: {ch.setup.name}  ({describe(ch.setup)})",
                f"  held-out {r.metric} change {ch.held_delta:+.3f}, "
                f"CI [{ch.held_lo:+.3f}, {ch.held_hi:+.3f}] -> {ch.held_verdict}, "
                f"memory {_pct(ch.setup.index_bytes, b.index_bytes)}",
            ]
    if r.out_dir is not None:
        lines.append(f"Proof file: {r.out_dir / 'proof.json'}")
    return "\n".join(lines)


def markdown(r: RunResult) -> str:
    g = r.config.gate
    b, c = r.baseline, r.candidate
    icon = {"PASS": "✅", "WARN": "⚠️", "BLOCK": "⛔", "INCONCLUSIVE": "❔"}[r.verdict]
    out = [
        f"## RAGShift: {icon} {r.verdict}",
        "",
        f"_{EXPLAIN[r.verdict]}_",
        "",
        "| | baseline | candidate | change |",
        "|---|---|---|---|",
        f"| {r.metric} | {r.scores[b.name].mean():.3f} | {r.scores[c.name].mean():.3f} "
        f"| {r.diff.mean:+.3f} |",
        f"| index memory | {human_bytes(b.index_bytes)} | {human_bytes(c.index_bytes)} "
        f"| {_pct(c.index_bytes, b.index_bytes)} |",
        f"| p95 latency | {_ms(b.latency_p95_ms)} | {_ms(c.latency_p95_ms)} | |",
        (
            f"| corpus embedding cost | ${b.embed_cost_usd:.4f} | ${c.embed_cost_usd:.4f} | |"
            if b.embed_cost_usd or c.embed_cost_usd
            else "| corpus embedding cost | not priced | not priced | |"
        ),
        "",
        f"**{g.confidence:.0%} CI (paired bootstrap):** [{r.diff.lo:+.3f}, {r.diff.hi:+.3f}] · "
        f"**allowed drop:** {g.margin:.3f} · **MDE:** {r.mde:.3f} · "
        f"**questions:** {len(r.qids)} ({r.dataset.name})",
        "",
        f"_p95 latency: per-query time on this machine (embed the query + RAGShift's exact "
        f"search), {r.config.costs.latency_queries} queries; compare setups, not databases._",
        "",
        f"**Preview:** {r.preview.n_changed} of {r.preview.n_queries} questions get a different "
        f"top {c.pipeline.retriever.top_k} (mean overlap {r.preview.mean_jaccard:.2f}).",
    ]
    a = r.attribution
    if a.shares:
        out += [
            "",
            "### Who caused it (Shapley)",
            "",
            "| component | share | CI |",
            "|---|---|---|",
        ]
        for s in sorted(a.shares, key=lambda s: s.value):
            out.append(f"| {s.component} | {s.value:+.3f} | [{s.lo:+.3f}, {s.hi:+.3f}] |")
        for t in a.interactions:
            out.append(
                f"| _interaction {t.a} × {t.b}_ | {t.value:+.3f} | [{t.lo:+.3f}, {t.hi:+.3f}] |"
            )
        main = a.main_cause
        out += [
            "",
            f"**Main cause:** {main.component}" if main is not None else f"_{NO_CLEAR_CAUSE}_",
        ]
        out += [
            "",
            "### All setups",
            "",
            f"| setup | {r.metric} | index memory | p95 latency |",
            "|---|---|---|---|",
        ]
        for mask in sorted(r.shadow.setups):
            s = r.shadow.setups[mask]
            out.append(
                f"| {s.name} | {r.scores[s.name].mean():.3f} | {human_bytes(s.index_bytes)} "
                f"| {_ms(s.latency_p95_ms)} |"
            )
    warn = limit_warnings(r)
    if warn:
        out += ["", "**Truncated chunks:**", "", *[f"- ⚠️ {w}" for w in warn]]
    rec = r.recommendation
    if rec is not None:
        out += ["", "### Cheapest safe setup", ""]
        if rec.chosen is None:
            out.append("No setup passed on both the tuning and held-out questions.")
        elif rec.keeps_baseline:
            out.append("Keep the baseline: no cheaper setup passed on both halves.")
        else:
            ch = rec.chosen
            out.append(
                f"**{ch.setup.name}** ({describe(ch.setup)}): held-out change "
                f"{ch.held_delta:+.3f}, CI [{ch.held_lo:+.3f}, {ch.held_hi:+.3f}] → "
                f"{ch.held_verdict}; index memory {_pct(ch.setup.index_bytes, b.index_bytes)}."
            )
        out.append(
            f"\n_Tuning on {rec.n_tune} questions, checked on {rec.n_held} held-out questions, "
            f"ranked by {rec.rank_by}._"
        )
    out += ["", f"<sub>ragshift {r.version} · run {r.created}</sub>", ""]
    return "\n".join(out)


def _num(x: float | None) -> float | None:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    return round(float(x), 6)


def proof(r: RunResult) -> dict:
    g = r.config.gate

    def setup_dict(s: SetupResult) -> dict:
        return {
            "name": s.name,
            "config": s.pipeline.model_dump(),
            "config_hash": s.pipeline.fingerprint(),
            "mean": _num(r.scores[s.name].mean()),
            "n_chunks": s.n_chunks,
            "dim": s.dim,
            "index_bytes": s.index_bytes,
            "passage_tokens": s.passage_tokens,
            "embed_cost_usd": _num(s.embed_cost_usd),
            "query_cost_per_1k_usd": _num(s.query_cost_per_1k_usd),
            "latency_p50_ms": _num(s.latency_p50_ms),
            "latency_p95_ms": _num(s.latency_p95_ms),
            "token_limit": s.token_limit,
            "chunks_over_token_limit": s.over_limit,
        }

    setups = [r.shadow.setups[m] for m in sorted(r.shadow.setups)]
    data = {
        "ragshift_version": r.version,
        "created": r.created,
        "config": r.config.model_dump(),
        "config_hash": r.config.fingerprint(),
        "dataset": {
            "name": r.dataset.name,
            "fingerprint": r.dataset.fingerprint(),
            "n_documents": len(r.dataset.corpus),
            "n_questions": len(r.qids),
        },
        "metric": r.metric,
        "seeds": {"bootstrap": g.seed, "split": r.config.recommend.split_seed},
        "verdict": {
            "verdict": r.verdict,
            "mean_change": _num(r.diff.mean),
            "ci": [_num(r.diff.lo), _num(r.diff.hi)],
            "confidence": g.confidence,
            "margin": g.margin,
            "mde": _num(r.mde),
            "n_boot": g.n_boot,
            "exit_code": r.exit_code,
        },
        "components": r.shadow.components,
        "main_cause": r.attribution.main_cause.component if r.attribution.main_cause else None,
        "shapley": [
            {"component": s.component, "value": _num(s.value), "ci": [_num(s.lo), _num(s.hi)]}
            for s in r.attribution.shares
        ],
        "interactions": [
            {"pair": [t.a, t.b], "value": _num(t.value), "ci": [_num(t.lo), _num(t.hi)]}
            for t in r.attribution.interactions
        ],
        "setups": [setup_dict(s) for s in setups],
        "environment": environment(),
        "models": models([s.pipeline.embedder for s in setups]),
        "preview": {
            "n_changed": r.preview.n_changed,
            "n_set_changed": r.preview.n_set_changed,
            "mean_jaccard": _num(r.preview.mean_jaccard),
        },
        "per_question": {
            q: {s.name: _num(r.scores[s.name][i]) for s in setups} for i, q in enumerate(r.qids)
        },
        "cache": r.cache_stats,
    }
    rec = r.recommendation
    if rec is not None:
        data["recommendation"] = {
            "chosen": rec.chosen.setup.name if rec.chosen else None,
            "keeps_baseline": rec.keeps_baseline,
            "n_tune": rec.n_tune,
            "n_held_out": rec.n_held,
            "rank_by": rec.rank_by,
            "options": [
                {
                    "name": o.setup.name,
                    "config_hash": o.setup.pipeline.fingerprint(),
                    "index_bytes": o.setup.index_bytes,
                    "tune": {
                        "change": _num(o.tune_delta),
                        "ci": [_num(o.tune_lo), _num(o.tune_hi)],
                        "verdict": o.tune_verdict,
                    },
                    "held_out": None
                    if o.held_verdict is None
                    else {
                        "change": _num(o.held_delta),
                        "ci": [_num(o.held_lo), _num(o.held_hi)],
                        "verdict": o.held_verdict,
                    },
                }
                for o in rec.options
            ],
        }
    data["proof_hash"] = stable_hash(data, length=64)
    return data


def write_outputs(r: RunResult, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "proof.json").write_text(json.dumps(proof(r), indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(markdown(r), encoding="utf-8")
    return out_dir
