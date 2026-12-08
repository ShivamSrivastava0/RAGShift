"""RAGShift: check a retrieval change before it ships.

How small can the vector index get without hurting search, and did a new embedding
model, chunk size or top-k make results worse? Verdicts come with confidence intervals
and a proof file.
"""

__version__ = "0.4.0"

from ragshift.api import RunResult, preview, recommend, run, shrink, shrink_vectors  # noqa: E402
from ragshift.config import ConfigError, RagShiftConfig, load_config, parse_config  # noqa: E402

__all__ = [
    "ConfigError",
    "RagShiftConfig",
    "RunResult",
    "load_config",
    "parse_config",
    "preview",
    "recommend",
    "run",
    "shrink",
    "shrink_vectors",
]
