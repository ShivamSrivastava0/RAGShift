"""Shrink outputs: a Markdown report for a pull request and a proof.json."""

from __future__ import annotations

import json
from pathlib import Path

from ragshift.costs import human_bytes, ratio
from ragshift.env import environment, models
from ragshift.hashing import stable_hash
from ragshift.shrink.analysis import MethodResult, ShrinkResult
from ragshift.verdict import EXPLAIN

ICON = {"PASS": "✅", "WARN": "⚠️", "BLOCK": "⛔", "INCONCLUSIVE": "❔"}

NOTES = {
    "float16": "half-precision floats",
    "int8": "one byte per dimension (per-dimension min/max scale)",
    "binary": "one sign bit per dimension",
    "rescore": "binary shortlist re-scored with int8 codes kept on disk",
    "dims": "first N dimensions, re-normalised (needs a Matryoshka-trained model)",
}


def _num(x: float | None, digits: int = 6) -> float | None:
    return None if x is None else round(float(x), digits)


SIZE_SCOPE = (
    "Sizes are vector storage only. IDs, metadata and index structures (such as an HNSW "
    "graph) come on top for every method and do not shrink, so a whole index shrinks less."
)


def _times(r: ShrinkResult, m: MethodResult) -> str:
    return ratio(r.reference_bytes, m.memory_bytes)


def markdown(r: ShrinkResult) -> str:
    sc, g = r.config.shrink, r.config.gate
    ch = r.chosen
    if ch is not None:
        title = f"## RAGShift shrink: ✅ ship `{ch.spec}`, {_times(r, ch)} smaller vectors"
    else:
        title = "## RAGShift shrink: ⛔ no compression passed, keep float32"
    where = (
        r.dataset_name
        if r.source == "vectors"
        else f"{r.dataset_name}, {r.n_documents:,} documents"
    )
    out = [
        title,
        "",
        f"{r.n_vectors:,} vectors × {r.dim} dims ({where}), "
        f"float32 index {human_bytes(r.reference_bytes)}; {len(r.qids)} questions, "
        f"top {r.top_k}.",
        "",
    ]
    if r.queries_note:
        out += [f"> ⚠️ {r.queries_note}", ""]
    if r.methods_note:
        out += [f"> {r.methods_note}", ""]
    head = f"| method | index | vs float32 | kept top-{r.top_k} | CI |"
    sep = "|---|---|---|---|---|"
    if r.has_labels:
        head += f" {r.metric} change | CI |"
        sep += "---|---|"
    timed = r.reference_speed is not None
    if timed:
        head += " search ms/query | vs float32 |"
        sep += "---|---|"
    head += " verdict |"
    sep += "---|"
    out += [head, sep]
    out.append(
        f"| float32 | {human_bytes(r.reference_bytes)} | 1x | 1.00 | |"
        + (" reference | |" if r.has_labels else "")
        + (f" {r.reference_speed.ms_per_query:.3f} | 1x |" if r.reference_speed else "")
        + " reference |"
    )
    for m in r.methods:
        a = m.agreement_ci
        name = f"**{m.spec}**" if m is ch else m.spec
        row = (
            f"| {name} | {human_bytes(m.memory_bytes)} | {_times(r, m)} smaller | {a.mean:.3f} "
            f"| [{a.lo:.3f}, {a.hi:.3f}] |"
        )
        if r.has_labels and m.diff is not None:
            row += f" {m.diff.mean:+.3f} | [{m.diff.lo:+.3f}, {m.diff.hi:+.3f}] |"
        if timed:
            x = r.speedup(m)
            ms = f"{m.speed.ms_per_query:.3f}" if m.speed else "-"
            row += f" {ms} | {_speed_ratio(x)} |"
        row += f" {ICON[m.verdict]} {m.verdict} |"
        out.append(row)
    out.append("")
    if r.speed_note:
        out += [f"<sub>{r.speed_note}</sub>", ""]
    elif timed:
        out += [
            "<sub>search = FAISS exact search, one thread, median of single queries; "
            "relative to float32 on the same machine.</sub>",
            "",
        ]
    if ch is not None:
        out.append(
            f"**Recommendation:** `{ch.spec}`: {human_bytes(r.reference_bytes)} → "
            f"{human_bytes(ch.memory_bytes)} in memory; keeps {ch.agreement_ci.mean:.1%} of the "
            f"float32 top-{r.top_k}"
            + (
                f", {r.metric} change {ch.diff.mean:+.3f} "
                f"(CI [{ch.diff.lo:+.3f}, {ch.diff.hi:+.3f}])."
                if ch.diff is not None
                else "."
            )
        )
        if ch.method.rescore:
            out.append(
                "Re-scoring keeps int8 codes on disk: "
                f"{human_bytes(ch.disk_bytes)} stored in total."
            )
        saving = r.monthly_saving()
        if saving is not None and saving >= 0.01:
            out.append(
                f"Saves **${saving:,.2f}/month** of memory at ${sc.price_per_gb_month}/GB-month."
            )
        proj = r.projected(ch.method)
        if proj is not None:
            big = r.projected_monthly_saving()
            extra = r.projected_disk_extra(ch.method) or 0
            out.append(
                f"At {sc.project_vectors:,} vectors: {human_bytes(proj[0])} → "
                f"{human_bytes(proj[1])} in memory (linear in vectors)"
                + (f", plus {human_bytes(extra)} of int8 codes on disk" if extra else "")
                + (
                    f"; saves **${big:,.2f}/month** of memory at ${sc.price_per_gb_month}/GB-month."
                    if big is not None
                    else "."
                )
            )
        out.append("")
    out += [f"<sub>{SIZE_SCOPE}</sub>", ""]
    deciding = (
        f"the labelled {r.metric} gate (allowed drop {g.margin})"
        if r.has_labels
        else f"label-free agreement (keep at least {sc.min_agreement:.0%} of the top-{r.top_k})"
    )
    out += [
        "<details><summary>How this was checked</summary>",
        "",
        f"- Each question is searched against the float32 index and each compressed index. "
        f"Verdicts come from {deciding}, with a {g.confidence:.0%} paired bootstrap "
        f"({g.n_boot:,} resamples, seed {g.seed}) and the non-inferiority rule.",
        "- Agreement = share of the float32 top-k the compressed index returns. It needs no "
        "labels, so it can run on real logged queries.",
        "- Queries stay float32 and are scored against the stored codes (asymmetric search).",
        "",
        "| verdict | meaning |",
        "|---|---|",
        *[f"| {v} | {EXPLAIN[v]} |" for v in ("PASS", "WARN", "BLOCK", "INCONCLUSIVE")],
        "",
        "Method notes: " + "; ".join(f"`{k}`: {v}" for k, v in NOTES.items()) + ".",
        "",
        "</details>",
        "",
        f"<sub>ragshift {r.version} · shrink {r.created}</sub>",
        "",
    ]
    return "\n".join(out)


def _speed_ratio(x: float | None) -> str:
    if x is None:
        return "-"
    return f"{x:.1f}x faster" if x >= 1 else f"{1 / x:.1f}x slower"


def _speed(s) -> dict | None:
    if s is None:
        return None
    return {"ms_per_query": _num(s.ms_per_query), "n_queries": s.n_queries}


def _config_dump(r: ShrinkResult) -> dict:
    data = r.config.model_dump()
    if r.source == "vectors":  # dataset and pipelines were not used; don't record them
        return {key: data[key] for key in ("gate", "shrink")}
    return data


def proof(r: ShrinkResult) -> dict:
    sc, g = r.config.shrink, r.config.gate

    def method(m: MethodResult) -> dict:
        a = m.agreement_ci
        return {
            "spec": m.spec,
            "memory_bytes": m.memory_bytes,
            "disk_bytes": m.disk_bytes,
            "verdict": m.verdict,
            "agreement": {
                "mean": _num(a.mean),
                "ci": [_num(a.lo), _num(a.hi)],
                "mde": _num(m.agreement_mde),
                "verdict": m.agreement_verdict,
            },
            "top1_kept": _num(m.top1_kept),
            "speed": _speed(m.speed),
            "n_changed": m.n_changed,
            "quality": None
            if m.diff is None
            else {
                "metric": r.metric,
                "change": _num(m.diff.mean),
                "ci": [_num(m.diff.lo), _num(m.diff.hi)],
                "mde": _num(m.mde),
                "verdict": m.quality_verdict,
            },
        }

    per_q: dict[str, dict] = {}
    for i, q in enumerate(r.qids):
        row: dict = {"agreement": {m.spec: _num(m.agreement[i]) for m in r.methods}}
        if r.reference_scores is not None:
            row["score"] = {"float32": _num(r.reference_scores[i])}
            row["score"].update(
                {m.spec: _num(m.scores[i]) for m in r.methods if m.scores is not None}
            )
        per_q[q] = row

    ch = r.chosen
    data = {
        "kind": "shrink",
        "ragshift_version": r.version,
        "created": r.created,
        "source": r.source,
        "config": _config_dump(r),
        "config_hash": r.config.fingerprint(),
        "pipeline_hash": r.pipeline.fingerprint() if r.pipeline is not None else None,
        "queries_note": r.queries_note,
        "methods_note": r.methods_note,
        "dataset": {
            "name": r.dataset_name,
            "fingerprint": r.data_fingerprint,
            "n_documents": r.n_documents,
            "n_questions": len(r.qids),
            "labelled": r.has_labels,
        },
        "index": {
            "n_vectors": r.n_vectors,
            "dim": r.dim,
            "top_k": r.top_k,
            "float32_bytes": r.reference_bytes,
        },
        "gate": {
            "deciding": "labelled" if r.has_labels else "agreement",
            "metric": r.metric,
            "margin": g.margin,
            "min_agreement": sc.min_agreement,
            "confidence": g.confidence,
            "n_boot": g.n_boot,
            "seed": g.seed,
            "rescore_multiplier": sc.rescore_multiplier,
        },
        "methods": [method(m) for m in r.methods],
        "speed": {
            "engine": "faiss exact search, 1 thread, median of single queries",
            "float32": _speed(r.reference_speed),
            "note": r.speed_note,
        },
        "chosen": ch.spec if ch else None,
        "savings": {
            "bytes": r.saved_bytes,
            "fraction_of_float32": _num(r.reduction),
            "usd_per_month": _num(r.monthly_saving(), 2),
            "usd_per_month_projected": _num(r.projected_monthly_saving(), 2),
            "price_per_gb_month": sc.price_per_gb_month,
            "projection": None
            if not sc.project_vectors
            else {
                "vectors": sc.project_vectors,
                "float32_bytes": (r.projected(None) or (0, 0))[0],
                "chosen_bytes": (r.projected(ch.method) or (0, 0))[1] if ch else None,
            },
        },
        "environment": environment(),
        "models": models([r.pipeline.embedder] if r.pipeline is not None else []),
        "per_question": per_q,
        "cache": r.cache_stats,
        "exit_code": 0 if ch is not None else 1,
    }
    data["proof_hash"] = stable_hash(data, length=64)
    return data


def write_outputs(r: ShrinkResult, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "proof.json").write_text(json.dumps(proof(r), indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(markdown(r), encoding="utf-8")
    return out_dir
