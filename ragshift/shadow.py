"""Shadow run: build every mix of baseline and candidate components (2^k setups)."""

from __future__ import annotations

from dataclasses import dataclass

from ragshift.config import ConfigError, PipelineConfig
from ragshift.engine import Engine, SetupResult
from ragshift.pipeline.embedders import query_identity

COMPONENTS = ("chunker", "embedder", "retriever", "top_k")
MAX_EXACT_COMPONENTS = 5


def component_value(p: PipelineConfig, comp: str) -> object:
    if comp == "chunker":
        return p.chunker.model_dump()
    if comp == "embedder":
        return None if p.embedder is None else query_identity(p.embedder)
    if comp == "retriever":
        return p.retriever.model_dump(exclude={"top_k"})
    if comp == "top_k":
        return p.retriever.top_k
    raise KeyError(comp)


def changed_components(base: PipelineConfig, cand: PipelineConfig) -> list[str]:
    return [c for c in COMPONENTS if component_value(base, c) != component_value(cand, c)]


def mix(base: PipelineConfig, cand: PipelineConfig, switched: list[str]) -> PipelineConfig:
    """The baseline with the named components switched to the candidate's version."""
    data = base.model_dump(exclude={"name"})
    new = cand.model_dump(exclude={"name"})
    for comp in switched:
        if comp in ("chunker", "embedder"):
            data[comp] = new[comp]
        elif comp == "retriever":
            data["retriever"] = {**new["retriever"], "top_k": data["retriever"]["top_k"]}
        elif comp == "top_k":
            data["retriever"]["top_k"] = new["retriever"]["top_k"]
    try:
        return PipelineConfig.model_validate(data)
    except ValueError as err:
        raise ConfigError(
            f"the mixed setup with new {', '.join(switched)} is not valid ({err}). "
            "Give the baseline and candidate an embedder each."
        ) from None


def setup_name(components: list[str], mask: int) -> str:
    if mask == 0:
        return "baseline"
    if mask == (1 << len(components)) - 1:
        return "candidate"
    return "new " + " + ".join(c for i, c in enumerate(components) if mask >> i & 1)


@dataclass
class ShadowResult:
    components: list[str]
    setups: dict[int, SetupResult]  # bitmask of switched components -> result

    @property
    def baseline(self) -> SetupResult:
        return self.setups[0]

    @property
    def candidate(self) -> SetupResult:
        return self.setups[(1 << len(self.components)) - 1]


def run_shadow(engine: Engine, mixed: bool = True) -> ShadowResult:
    base, cand = engine.config.baseline, engine.config.candidate
    comps = changed_components(base, cand)
    if len(comps) > MAX_EXACT_COMPONENTS:
        raise ConfigError(f"{len(comps)} components changed; exact Shapley supports up to 5")
    n = len(comps)
    full = (1 << n) - 1
    masks = range(1 << n) if mixed else sorted({0, full})
    setups: dict[int, SetupResult] = {}
    masks = list(masks)
    for i, mask in enumerate(masks, start=1):
        switched = [c for j, c in enumerate(comps) if mask >> j & 1]
        pipeline = mix(base, cand, switched)
        name = setup_name(comps, mask)
        engine.reporter.step(f"Setup {i}/{len(masks)}: {name}")
        setups[mask] = engine.run_setup(pipeline, name, mask)
    return ShadowResult(components=comps, setups=setups)
