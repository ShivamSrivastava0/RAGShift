"""Shrink: compress an embedding index and prove, without labels, what it costs."""

from ragshift.shrink.methods import CompressedIndex, Method, SpecError, parse_method

__all__ = ["CompressedIndex", "Method", "SpecError", "parse_method"]
