"""Pydantic models for ragshift.yaml.

The candidate (and every recommender candidate) only has to state what changes:
any field it leaves out is taken from the baseline.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ragshift.hashing import stable_hash

METRIC_RE = re.compile(r"^(ndcg|recall|hit|mrr)@(\d+)$")
Verdict = Literal["PASS", "WARN", "BLOCK", "INCONCLUSIVE"]


class ConfigError(ValueError):
    """Raised with a readable message when ragshift.yaml is invalid."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetConfig(_Model):
    kind: Literal["beir", "jsonl", "toy"] = "toy"
    name: str | None = None
    path: str | None = None
    split: str = "test"
    max_queries: int | None = Field(None, ge=1)

    @model_validator(mode="after")
    def _check(self) -> DatasetConfig:
        if self.kind == "beir" and not self.name:
            raise ValueError("dataset.kind 'beir' needs dataset.name, for example 'scifact'")
        if self.kind == "beir" and not re.match(r"^[a-z0-9][a-z0-9-]{0,63}$", self.name or ""):
            raise ValueError(f"dataset.name {self.name!r} is not a BEIR id, e.g. 'scifact'")
        if self.kind == "jsonl" and not self.path:
            raise ValueError("dataset.kind 'jsonl' needs dataset.path (a folder)")
        return self


class ChunkerConfig(_Model):
    strategy: Literal["fixed", "sentence"] = "sentence"
    size: int = Field(256, ge=8, le=8192, description="Chunk size in whitespace tokens")
    overlap: int = Field(0, ge=0)
    # Changes only the order documents are chunked and indexed in. Used by the
    # MigrationBench no-op control; it must never change a verdict.
    shuffle_seed: int | None = None

    @model_validator(mode="after")
    def _check(self) -> ChunkerConfig:
        if self.overlap >= self.size:
            raise ValueError(
                f"chunker.overlap ({self.overlap}) must be smaller than chunker.size ({self.size})"
            )
        return self


class EmbedderConfig(_Model):
    model: str
    # "auto" looks the prefix up from the model name; null or "" means no prefix.
    query_prefix: str | None = "auto"
    passage_prefix: str | None = "auto"
    max_seq_length: int | None = Field(None, ge=8)
    # Hugging Face revision (commit hash, tag or branch) to pin the model's weights. Pin a
    # commit hash for results that cannot change when the model is updated upstream.
    revision: str | None = Field(None, pattern=r"^[A-Za-z0-9._/-]{1,100}$")
    # Runtime-only settings: they do not change results, so they are not part of cache keys.
    batch_size: int = Field(32, ge=1)
    device: str | None = None


class RetrieverConfig(_Model):
    kind: Literal["faiss", "bm25", "hybrid"] = "faiss"
    top_k: int = Field(10, ge=1, le=1000)
    alpha: float = Field(0.5, ge=0.0, le=1.0, description="Hybrid: weight of the dense score")
    bm25_k1: float = Field(0.9, gt=0)
    bm25_b: float = Field(0.4, ge=0, le=1)


class PipelineConfig(_Model):
    chunker: ChunkerConfig = Field(default_factory=ChunkerConfig)
    embedder: EmbedderConfig | None = None
    retriever: RetrieverConfig = Field(default_factory=RetrieverConfig)
    name: str | None = None

    @model_validator(mode="after")
    def _check(self) -> PipelineConfig:
        if self.retriever.kind != "bm25" and self.embedder is None:
            raise ValueError(f"retriever.kind '{self.retriever.kind}' needs an embedder")
        return self

    def fingerprint(self) -> str:
        data = self.model_dump(exclude={"name"})
        if data.get("embedder"):
            data["embedder"].pop("batch_size", None)
            data["embedder"].pop("device", None)
        return stable_hash(data)


class GateConfig(_Model):
    metric: str = "ndcg@10"
    margin: float = Field(0.02, ge=0, description="Allowed drop in the metric")
    confidence: float = Field(0.95, gt=0.5, lt=1)
    power: float = Field(0.8, gt=0.5, lt=1)
    n_boot: int = Field(10_000, ge=200)
    seed: int = 0
    fail_on: list[Verdict] = Field(default_factory=lambda: ["BLOCK", "INCONCLUSIVE"])

    @field_validator("metric")
    @classmethod
    def _metric(cls, v: str) -> str:
        v = v.strip().lower()
        if not METRIC_RE.match(v):
            raise ValueError("metric must look like ndcg@10, recall@10, hit@5 or mrr@10")
        return v


class CostsConfig(_Model):
    prices_per_million_tokens: dict[str, float] = Field(default_factory=dict)
    measure_latency: bool = True
    latency_queries: int = Field(50, ge=1)
    warmup: int = Field(5, ge=0)


class RecommendConfig(_Model):
    enabled: bool = True
    split_seed: int = 7
    held_out: float = Field(0.5, gt=0, lt=1)
    rank_by: Literal["memory", "embed_cost", "latency_p95"] = "memory"
    include_mixed: bool = True
    candidates: list[PipelineConfig] = Field(default_factory=list)


DEFAULT_SHRINK_METHODS = ["float16", "int8", "binary+rescore", "binary"]


class ShrinkConfig(_Model):
    """`ragshift shrink`: compress the baseline's vectors and check what it costs."""

    methods: list[str] = Field(default_factory=lambda: list(DEFAULT_SHRINK_METHODS))
    # Label-free gate: mean share of the float32 top-k that the compressed index keeps.
    min_agreement: float = Field(0.9, gt=0, le=1)
    # binary+rescore re-scores this many chunks per returned result (shortlist = k x this).
    # Hamming shortlists need depth: on SciFact/NFCorpus (bge-small), x10 kept 82-88% of
    # the float32 top 10, x30 keeps 93-96%. Re-scoring 300 int8 codes costs ~0.1 ms.
    rescore_multiplier: int = Field(30, ge=1, le=100)
    # Time each method's search with FAISS when it is installed (pip install ragshift[speed]).
    measure_speed: bool = True
    # Optional: monthly price of one GB of vector storage/RAM, for a $ saving line.
    price_per_gb_month: float | None = Field(None, ge=0)
    # Optional: also show index sizes at this many vectors (the formula is linear).
    project_vectors: int | None = Field(None, ge=1)

    @field_validator("methods")
    @classmethod
    def _methods(cls, v: list[str]) -> list[str]:
        from ragshift.shrink.methods import SpecError, parse_method

        if not v:
            raise ValueError("shrink.methods needs at least one method")
        out: list[str] = []
        for spec in v:
            try:
                m = parse_method(spec)
            except SpecError as err:
                raise ValueError(str(err)) from None
            if m.spec not in out and not m.is_reference:
                out.append(m.spec)
        if not out:
            raise ValueError("shrink.methods lists only float32, the reference itself")
        return out


def _check_spec(spec: str) -> str:
    from ragshift.shrink.methods import SpecError, parse_method

    try:
        return parse_method(spec).spec
    except SpecError as err:
        raise ValueError(str(err)) from None


class TuneConfig(_Model):
    """`ragshift tune`: try every combination of these and pick the best tested setup.

    Each list holds options; an empty list keeps the baseline's value. Chunker and
    retriever options are merged onto the baseline's; an embedder option replaces it.
    """

    chunkers: list[dict[str, Any]] = Field(default_factory=list)
    embedders: list[dict[str, Any]] = Field(default_factory=list)
    retrievers: list[dict[str, Any]] = Field(default_factory=list)
    top_k: list[int] = Field(default_factory=list)
    compression: list[str] = Field(default_factory=lambda: ["float32"])
    # A guard against grids that would take hours: setups = product of the list lengths.
    max_setups: int = Field(200, ge=1, le=5000)

    @field_validator("compression")
    @classmethod
    def _compression(cls, v: list[str]) -> list[str]:
        out: list[str] = []
        for spec in v or ["float32"]:
            s = _check_spec(spec)
            if s not in out:
                out.append(s)
        return out

    @field_validator("top_k")
    @classmethod
    def _top_k(cls, v: list[int]) -> list[int]:
        if any(k < 1 or k > 1000 for k in v):
            raise ValueError("tune.top_k values must be between 1 and 1000")
        return sorted(set(v))


class BuildConfig(_Model):
    """`ragshift build`: write the baseline pipeline as a ready-to-search index."""

    compression: str = "float32"
    out: str = "ragshift-index"

    @field_validator("compression")
    @classmethod
    def _compression(cls, v: str) -> str:
        return _check_spec(v)


class RagShiftConfig(_Model):
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    baseline: PipelineConfig
    candidate: PipelineConfig
    gate: GateConfig = Field(default_factory=GateConfig)
    costs: CostsConfig = Field(default_factory=CostsConfig)
    recommend: RecommendConfig = Field(default_factory=RecommendConfig)
    shrink: ShrinkConfig = Field(default_factory=ShrinkConfig)
    tune: TuneConfig = Field(default_factory=TuneConfig)
    build: BuildConfig = Field(default_factory=BuildConfig)
    cache_dir: str = ".ragshift"

    @model_validator(mode="before")
    @classmethod
    def _inherit_from_baseline(cls, data: Any) -> Any:
        """Fill every field the candidate leaves out from the baseline."""
        if not isinstance(data, dict) or not isinstance(data.get("baseline"), dict):
            return data
        data = dict(data)
        base = data["baseline"]
        # no candidate (a shrink-only config) means "same as the baseline"
        data["candidate"] = merge_pipeline(base, data.get("candidate") or {})
        rec = data.get("recommend")
        if isinstance(rec, dict) and isinstance(rec.get("candidates"), list):
            rec = dict(rec)
            rec["candidates"] = [
                merge_pipeline(base, c) if isinstance(c, dict) else c for c in rec["candidates"]
            ]
            data["recommend"] = rec
        return data

    def fingerprint(self) -> str:
        return stable_hash(self.model_dump())


def merge_pipeline(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge one level: override's chunker/embedder/retriever fields win."""
    out = copy.deepcopy(base)
    out.pop("name", None)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **value}
        else:
            out[key] = copy.deepcopy(value)
    return out


def format_validation_error(err: ValidationError, source: str = "the config") -> str:
    lines = [f"{source} is not valid:"]
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"]) or "(top level)"
        lines.append(f"  - {loc}: {e['msg']}")
    return "\n".join(lines)


def parse_config(data: dict[str, Any], source: str = "the config") -> RagShiftConfig:
    try:
        return RagShiftConfig.model_validate(data)
    except ValidationError as err:
        raise ConfigError(format_validation_error(err, source)) from None


def load_config(path: str | Path) -> RagShiftConfig:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as err:
        raise ConfigError(f"could not parse {path}: {err}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return parse_config(data, source=str(path))
