"""Integrity check for proof.json files.

`proof_hash` is a SHA-256 over the rest of the file (canonical JSON). Recomputing it
shows whether a proof was edited after it was written: a hand-tuned number or verdict
no longer matches. It is a checksum, not a signature: someone who edits the file can
also recompute the hash, so keep proofs where their history is tracked (CI artifacts,
a pull request).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ragshift.hashing import stable_hash


@dataclass
class ProofCheck:
    ok: bool
    kind: str
    claimed: str | None
    actual: str
    verdict: str | None


def verify_proof(path: str | Path) -> ProofCheck:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a RAGShift proof (top level is not an object)")
    claimed = data.pop("proof_hash", None)
    actual = stable_hash(data, length=64)
    kind = str(data.get("kind", "run"))
    if kind == "shrink":
        verdict = f"ship {data['chosen']}" if data.get("chosen") else "keep float32"
    elif kind == "tune":
        verdict = f"use {data.get('chosen')}" if data.get("switch") else "keep the baseline"
    else:
        v = data.get("verdict")
        verdict = v.get("verdict") if isinstance(v, dict) else None
    return ProofCheck(claimed == actual, kind, claimed, actual, verdict)
