# Releasing

How a version gets to PyPI and the GitHub Marketplace. Nothing here needs an API token:
PyPI trusts this repository's release workflow directly (trusted publishing).

## One-time setup

1. **PyPI trusted publisher.** Sign in at pypi.org, open *Your account → Publishing →
   Add a new pending publisher*, choose GitHub, and enter:

   | field | value |
   |---|---|
   | PyPI project name | `ragshift` |
   | Owner | `ShivamSrivastava0` |
   | Repository name | `RAGShift` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

2. **GitHub environment.** In the repository, *Settings → Environments → New
   environment*, name it `pypi`. Optionally add yourself under *Required reviewers*, so
   every upload waits for one click.

3. **Marketplace.** Two-factor authentication must be on for your GitHub account. The
   first time you tick "Publish this Action to the GitHub Marketplace", GitHub asks you to
   accept the Marketplace developer agreement.

## Each release

1. Check that CI is green on `main` (*Actions* tab).
2. Make sure `pyproject.toml`, `ragshift/__init__.py` and the top of `CHANGELOG.md` all
   carry the new version. The release workflow stops if the tag differs from the
   version in `pyproject.toml`.
3. On GitHub: *Releases → Draft a new release*.
   - *Choose a tag*: type `v0.5.0`, pick "Create new tag on publish", target `main`.
   - Title: `RAGShift 0.5.0`.
   - Notes: paste that version's section from `CHANGELOG.md`.
   - Tick **Publish this Action to the GitHub Marketplace**; primary category *Testing*,
     secondary *Continuous integration*.
4. *Publish release*. The tag starts `release.yml`: tests, build, then upload to PyPI.
   Watch it on the *Actions* tab; with a required reviewer, approve the `pypi` step.
5. Check: `pip install ragshift==0.5.0` in a fresh environment, then
   `ragshift --version` and `ragshift init --toy && ragshift shrink ragshift.yaml`.

A version number can be uploaded to PyPI only once. If something is wrong after
publishing, fix it and release `0.5.1`.

## Repository page

GitHub's *About* box (the gear next to it on the repository page) is not stored in the
repository, so it has to be set by hand. Suggested:

- Description: `Find the best RAG retrieval setup for your data, prove it on held-out
  questions, and build it as a searchable index. Tunes models, chunking, hybrid search
  and vector compression; gates every change in CI.`
- Website: `https://pypi.org/project/ragshift/`
- Topics: `rag`, `retrieval`, `embeddings`, `vector-search`, `quantization`,
  `binary-quantization`, `hybrid-search`, `hyperparameter-tuning`, `faiss`,
  `evaluation`, `github-actions`, `python`
