"""Non-inferiority verdict: is the change no worse than the allowed drop (margin)?

PASS          L >= -margin                       confident the change is within tolerance
BLOCK         U <  -margin                       confident it is worse than allowed
WARN          interval crosses -margin, MDE <= margin   borderline with enough data
INCONCLUSIVE  interval crosses -margin, MDE >  margin   too few questions to decide
"""

from __future__ import annotations

EXPLAIN = {
    "PASS": "confident the change is within the allowed drop",
    "BLOCK": "confidently worse than the allowed drop",
    "WARN": "borderline: the interval crosses the allowed drop; a human decides",
    "INCONCLUSIVE": "too few questions to decide; add more questions",
}


def decide(lo: float, hi: float, mde: float, margin: float) -> str:
    if lo >= -margin:
        return "PASS"
    if hi < -margin:
        return "BLOCK"
    return "WARN" if mde <= margin else "INCONCLUSIVE"


def exit_code(verdict: str, fail_on: list[str]) -> int:
    return 1 if verdict in fail_on else 0
