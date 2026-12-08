"""What produced a result: library versions, platform and the exact model weights.

Recorded in every proof.json (and covered by its proof_hash), so a result can be traced
to the software and model commit that produced it.
"""

from __future__ import annotations

import platform
from importlib.metadata import PackageNotFoundError, version

from ragshift import __version__
from ragshift.config import EmbedderConfig
from ragshift.pipeline.embedders import model_commit

PACKAGES = ("numpy", "torch", "transformers", "sentence-transformers", "faiss-cpu")


def _version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def environment() -> dict:
    return {
        "ragshift": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: _version(name) for name in PACKAGES},
    }


def models(embedders: list[EmbedderConfig | None]) -> dict[str, str | None]:
    """Model name -> Hugging Face commit of the weights used (None when not applicable)."""
    out: dict[str, str | None] = {}
    for em in embedders:
        if em is not None and em.model not in out:
            out[em.model] = model_commit(em)
    return out
