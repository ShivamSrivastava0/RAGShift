"""RAGShift: cut RAG costs without breaking what works."""

__version__ = "0.3.0"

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
