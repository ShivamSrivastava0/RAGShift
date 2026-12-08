"""MigrationBench: planted faults with a known cause, to check RAGShift catches and blames them."""

from ragshift.bench.migrationbench import SCENARIOS, BenchRow, run_bench

__all__ = ["SCENARIOS", "BenchRow", "run_bench"]
