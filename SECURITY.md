# Security

## Reporting a vulnerability

Please report security issues privately through GitHub's
**Security → Report a vulnerability** on this repository, not in a public issue.
Expect an acknowledgement within a week. Fixes are released as a patch version and
noted in the changelog.

## What RAGShift does to stay safe

RAGShift runs on developer machines and in CI, reads config files and datasets, downloads
public benchmark data and loads embedding models. The defences:

| Risk | Defence |
|---|---|
| Code execution from a cache directory shared between machines or CI jobs | No `pickle`. Results are JSON; arrays load with `numpy.load(allow_pickle=False)`. Cache keys are validated, so they cannot name a path outside the cache. |
| Code execution from a config file | YAML is read with `yaml.safe_load`; every field is validated by Pydantic with unknown keys rejected. |
| Malicious or corrupted dataset archive | Dataset names must be plain BEIR ids; downloads are capped at 4 GB, unpacked size at 16 GB; every archive path must resolve inside the data folder (zip slip). |
| Man-in-the-middle on downloads | TLS is always verified, against the OS trust store when `truststore` is available. Verification is never disabled. |
| Code execution from model repositories | Models load through `sentence-transformers` with `trust_remote_code` left at its default (`False`). Models that need custom code are not supported. |
| Tampered results | `proof.json` carries a SHA-256 over its contents; `ragshift verify` detects edits. This is a checksum, not a signature: keep proofs where history is tracked (CI artifacts, pull requests). |
| Vulnerable dependencies | CI audits the locked dependency set with `pip-audit`; Dependabot proposes updates. |
| Supply chain on release | Releases publish from CI through PyPI trusted publishing (OIDC, no stored tokens), only from a tag that matches the package version, after the tests pass. |

Not in scope: RAGShift does not sandbox the embedding models you choose. Use models
from sources you trust.
