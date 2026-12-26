# Public archive of SEMWEFT

This repository is the public archive of SEMWEFT. It holds two lines of history.

- `main` begins with one commit, tagged `v0.20.0`, that imports the tagged tree of the
  development repository. That tree differs from the development tag in exactly the two ways
  listed below. No other file was added, removed or changed.
- The tag `study-epoch` points at the original study commit
  `0573bd19dbcf43d5971cf35da687dc41ce06a09c`. It carries that commit and its five ancestors
  unchanged, with their original commit IDs, back to the first commit
  `d53c3b2d922bfbe481f819c4a64144bf5fd7001f`. The evidence records authenticate the initial
  experiments and the fresh-target study against these two commits. The commits are not part of
  the history of `main`.

## Differences from the development tag

| # | Path | Change | Reason |
|---|---|---|---|
| 1 | `evidence/release_0_9_0.json` | The value of `prior_preview_directory` is replaced by `"<redacted machine-local path>"`. SHA-256 before: `ca9031a8b77426e3d8d6c8bf7bcd0aebb4b5c15e397a9bd01ba60932d402c23c`. SHA-256 after: `484865b615976374126360688d88d8813992839f920b75c7c21638a8b99b6062`. | The value named a scratch folder on a development machine. It carries no scientific information. |
| 2 | `SANITIZATION.md` | Added (this file). | Documents the differences. |

## Changes after `v0.20.0`

Release `v0.21.0` updates the availability statement, re-renders the print, Word and offline web
editions and adds the repository checks. No measured value changes. `git diff --name-status
v0.20.0..HEAD` lists every file that `main` adds or changes relative to the published tag:

```text
M  .github/workflows/verify.yml
M  CHANGELOG.md
A  CONTRIBUTING.md
M  SANITIZATION.md
A  codemeta.json
A  compliance_profile.yaml
M  docs/README.md
A  docs/api/README.md
A  docs/api/index.md
A  docs/documentation-index.md
A  docs/guides/getting-started.md
A  docs/guides/manuscript-rendering.md
A  docs/guides/testing.md
A  docs/guides/versioning-and-releases.md
M  docs/manuscript/README.md
M  docs/manuscript/config.yaml
A  docs/manuscript/figures/README.md
A  docs/manuscript/standard/00_abstract.md
A  docs/manuscript/standard/01_introduction.md
A  docs/manuscript/standard/02_methods.md
A  docs/manuscript/standard/03_results.md
A  docs/manuscript/standard/04_discussion.md
A  docs/manuscript/standard/99_references.md
A  docs/releases/v0.21.0.md
A  docs/repository-standard.md
A  docs/verification.md
M  editions/SHA256SUMS
M  editions/html/evidence/index.html
M  editions/html/evidence/manuscript_bindings.json
M  evidence/manuscript_bindings.json
M  evidence/release_0_21_0.json
A  run.sh
A  scripts/check_versioning.py
M  scripts/publication_config.py
A  scripts/render_manuscript.py
M  src/semweft/__init__.py
M  tests/test_docs_links.py
```

## Effect on the checks

`evidence/release_0_20_0.json` records the SHA-256 of every tracked input of the development
tag. Here one input, `evidence/release_0_9_0.json`, holds the redacted value, so its recorded
digest is the "before" value above. `evidence/release_0_21_0.json` records the same
development digest for that path and the current digest for every other tracked input of this
release.

`scripts/verify_release.py` accepts only the recorded redacted digest above for
`evidence/release_0_9_0.json`. It rejects any other change to a receipt-listed input and any
tracked file that the receipt does not record.

Three checks read files from the study commits with `git show`:
`scripts/verify_evidence.py` (commit `d53c3b2d…`, through `evidence/study_manifest.json`),
`scripts/fresh_targets_analyze.py --check` and `tests/test_release_provenance.py` (commit
`0573bd19…`). A plain `git clone` fetches the `study-epoch` tag, and they pass. A single-branch
or shallow clone needs `git fetch origin tag study-epoch` first. With the tag present, the full
test suite passes in a fresh clone of this repository.

## Links into the development history

Links to earlier releases (`.../releases/tag/v0.x.y`) and to files at earlier commits
(`.../blob/<commit>/...`) in `CHANGELOG.md`, `docs/` and `evidence/` point into the development
repository, which is not public. Files at the six study commits can be read from the
`study-epoch` tag of this repository. The links are kept unaltered as part of the record.
