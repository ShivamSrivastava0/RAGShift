"""Tune outputs: report.md, proof.json and tuned.yaml."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ragshift.costs import human_bytes, ratio
from ragshift.env import environment, models
from ragshift.hashing import stable_hash
from ragshift.tune import TunedSetup, TuneResult, tuned_config

ICON = {"PASS": "✅", "WARN": "⚠️", "BLOCK": "⛔", "INCONCLUSIVE": "❔"}


def _num(x: float | None, digits: int = 6) -> float | None:
    return None if x is None else round(float(x), digits)


def headline(r: TuneResult) -> str:
    c = r.chosen
    if not r.switches:
        if r.pick.is_baseline:
            return "Keep your current setup: nothing tried was smaller and as good."
        return (
            f"Keep your current setup: the tuning pick ({r.pick.name}) did not hold up on "
            f"held-out questions ({r.held_verdict})."
        )
    return f"Switch to {c.name}: {change_text(r)}."


def size_text(new: int, old: int) -> str:
    if new == old:
        return "same index size"
    if new < old:
        return f"{ratio(old, new)} smaller index"
    return f"{ratio(new, old)} larger index"


def change_text(r: TuneResult) -> str:
    c, b = r.chosen, r.baseline
    change = c.held_mean - b.held_mean
    return (
        f"{r.metric} {change:+.3f} on held-out questions, "
        f"{size_text(c.index_bytes, b.index_bytes)} ({human_bytes(c.index_bytes)})"
    )


def markdown(r: TuneResult) -> str:
    g = r.config.gate
    lines = [
        "# RAGShift tune",
        "",
        f"**{headline(r)}**",
        "",
        f"Tried {len(r.setups)} setups on {r.dataset_name} ({len(r.qids)} questions). "
        f"Picked on {r.n_tune} questions, checked on {r.n_held} held-out questions "
        "the pick never saw.",
        "",
        "## The pick, checked on held-out questions",
        "",
        "| | setup | index | tuning | held-out |",
        "|---|---|---|---|---|",
    ]
    for label, s in (("today", r.baseline), ("best on tuning", r.best), ("pick", r.pick)):
        lines.append(
            f"| {label} | {s.name} | {human_bytes(s.index_bytes)} | {s.tune_mean:.3f} | "
            f"{s.held_mean:.3f} |"
        )
    lines += [
        "",
        f"Pick vs today on held-out: {r.held.mean:+.3f} {r.metric} "
        f"(95% CI {r.held.lo:+.3f} to {r.held.hi:+.3f}, MDE {r.held_mde:.3f}) "
        f"{ICON.get(r.held_verdict, '')} **{r.held_verdict}** (margin {g.margin}).",
        "",
        f"Optimism of the pick: tuning {r.pick.tune_mean:.3f}, held-out "
        f"{r.pick.held_mean:.3f}. The best setup on held-out questions in hindsight was "
        f"{r.held_best.name} ({r.held_best.held_mean:.3f}); it is shown, never used to pick.",
        "",
        "## Every setup tried",
        "",
        "Sorted by tuning score. `=best`: not measurably worse than the best (bootstrap "
        f"interval above -{g.margin}). `frontier`: no other setup is both smaller and better.",
        "",
        "| setup | index | tuning | vs best (CI) | |",
        "|---|---|---|---|---|",
    ]
    for s in r.setups:
        tags = [
            t
            for t, on in (
                ("pick", s is r.pick),
                ("=best", s.as_good_as_best),
                ("frontier", s.frontier),
                ("today", s.is_baseline),
            )
            if on
        ]
        v = s.vs_best
        ci = "" if v is None or s is r.best else f"{v.mean:+.3f} ({v.lo:+.3f}, {v.hi:+.3f})"
        lines.append(
            f"| {s.name} | {human_bytes(s.index_bytes)} | {s.tune_mean:.3f} | {ci} | "
            f"{' '.join(tags)} |"
        )
    lines += [
        "",
        "Index sizes are vector (and BM25 posting) storage only; IDs, metadata and graph "
        "structures come on top. Next: `ragshift build tuned.yaml` writes the chosen setup "
        "as a searchable index.",
        "",
    ]
    return "\n".join(lines)


def _setup(s: TunedSetup) -> dict:
    v = s.vs_best
    return {
        "name": s.name,
        "pipeline": s.pipeline.model_dump(mode="json"),
        "compression": s.compression,
        "n_chunks": s.n_chunks,
        "dim": s.dim,
        "index_bytes": s.index_bytes,
        "embed_cost_usd": _num(s.embed_cost_usd),
        "tuning_score": _num(s.tune_mean),
        "held_out_score": _num(s.held_mean),
        "vs_best": None if v is None else {"mean": _num(v.mean), "ci": [_num(v.lo), _num(v.hi)]},
        "as_good_as_best": s.as_good_as_best,
        "frontier": s.frontier,
        "baseline": s.is_baseline,
    }


def proof(r: TuneResult) -> dict:
    g = r.config.gate
    data = {
        "kind": "tune",
        "ragshift_version": r.version,
        "created": r.created,
        "config": r.config.model_dump(mode="json"),
        "config_hash": r.config.fingerprint(),
        "dataset": {
            "name": r.dataset_name,
            "fingerprint": r.data_fingerprint,
            "n_questions": len(r.qids),
        },
        "method": {
            "metric": r.metric,
            "split": {
                "seed": r.config.recommend.split_seed,
                "tuning": r.n_tune,
                "held_out": r.n_held,
            },
            "margin": g.margin,
            "confidence": g.confidence,
            "n_boot": g.n_boot,
            "seed": g.seed,
            "rule": "cheapest setup not measurably worse than the best on tuning questions; "
            "switch only if it passes against the baseline on held-out questions",
        },
        "pick": r.pick.name,
        "held_out_check": {
            "change": _num(r.held.mean),
            "ci": [_num(r.held.lo), _num(r.held.hi)],
            "mde": _num(r.held_mde),
            "verdict": r.held_verdict,
        },
        "chosen": r.chosen.name,
        "switch": r.switches,
        "headline": headline(r),
        "setups": [_setup(s) for s in r.setups],
        "per_question": {
            q: {s.name: _num(s.scores[i]) for s in r.setups} for i, q in enumerate(r.qids)
        },
        "environment": environment(),
        "models": models([s.pipeline.embedder for s in r.setups if s.dim is not None]),
        "cache": r.cache_stats,
    }
    data["proof_hash"] = stable_hash(data, length=64)
    return data


def write_outputs(r: TuneResult, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "proof.json").write_text(json.dumps(proof(r), indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(markdown(r), encoding="utf-8")
    header = (
        f"# Written by `ragshift tune` ({r.created}): {headline(r)}\n"
        "# Build it: ragshift build tuned.yaml\n"
    )
    body = yaml.safe_dump(tuned_config(r), sort_keys=False, allow_unicode=True)
    (out_dir / "tuned.yaml").write_text(header + body, encoding="utf-8")
    return out_dir
