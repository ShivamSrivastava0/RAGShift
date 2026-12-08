# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.0]

### Added
- Migration check: baseline vs candidate on the same questions, label-free preview,
  paired-bootstrap non-inferiority verdict (`PASS` / `WARN` / `BLOCK` / `INCONCLUSIVE`).
- Exact Shapley attribution over all 2^k mixed setups, with pairwise interactions.
- Recommender: cheapest setup that passes on tuning and held-out questions.
- Content-hash cache for chunks, embeddings and search results.
- `report.md` and `proof.json` outputs; CI exit codes.
- MigrationBench: planted faults with decoys and a no-op control.
