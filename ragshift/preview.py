"""Label-free preview: how many questions get a different top-k list.

If a question's ranked list is identical under both pipelines, its score difference is
exactly zero for every label-based metric, so this bounds how many questions can move.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ChangedQuery:
    qid: str
    text: str
    jaccard: float
    dropped: list[str]
    added: list[str]


@dataclass
class PreviewResult:
    n_queries: int
    n_changed: int  # ranked list differs (order or membership)
    n_set_changed: int  # set of documents differs
    mean_jaccard: float
    most_changed: list[ChangedQuery] = field(default_factory=list)

    @property
    def share_changed(self) -> float:
        return self.n_changed / self.n_queries if self.n_queries else 0.0


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def compare_rankings(
    base: dict[str, list[str]],
    cand: dict[str, list[str]],
    queries: dict[str, str],
    top_n: int = 5,
) -> PreviewResult:
    qids = sorted(queries)
    rows: list[ChangedQuery] = []
    n_changed = n_set_changed = 0
    total = 0.0
    for q in qids:
        a, b = base.get(q, []), cand.get(q, [])
        j = jaccard(a, b)
        total += j
        if a != b:
            n_changed += 1
        if set(a) != set(b):
            n_set_changed += 1
        rows.append(
            ChangedQuery(
                qid=q,
                text=queries[q],
                jaccard=j,
                dropped=[d for d in a if d not in set(b)],
                added=[d for d in b if d not in set(a)],
            )
        )
    rows.sort(key=lambda r: (r.jaccard, r.qid))
    return PreviewResult(
        n_queries=len(qids),
        n_changed=n_changed,
        n_set_changed=n_set_changed,
        mean_jaccard=total / len(qids) if qids else 1.0,
        most_changed=[r for r in rows if r.jaccard < 1.0][:top_n],
    )
