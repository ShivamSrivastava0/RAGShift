"""RAGShift: find, prove and build the best retrieval setup for your RAG data.

Tune chunking, embedding model, retriever, top-k and vector compression on your own
questions; check any change before it ships; then build the winner as a searchable
index. Every number comes with a confidence interval and a proof file.
"""

__version__ = "0.5.0"

# index loads the ragshift.shrink subpackage; import it before the api so that the name
# `shrink` ends up bound to the function, not the subpackage
from ragshift.index import Index  # noqa: E402, I001
from ragshift.api import (  # noqa: E402
    RunResult,
    build,
    preview,
    recommend,
    run,
    shrink,
    shrink_vectors,
    tune,
)
from ragshift.config import ConfigError, RagShiftConfig, load_config, parse_config  # noqa: E402

__all__ = [
    "ConfigError",
    "Index",
    "RagShiftConfig",
    "RunResult",
    "load_config",
    "parse_config",
    "preview",
    "recommend",
    "run",
    "shrink",
    "shrink_vectors",
    "build",
    "tune",
]
