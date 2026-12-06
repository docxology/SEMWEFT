# Working on SEMWEFT

Use the [documentation index](docs/README.md) to find the guide that owns each
method, data product, and verification command. The [README](README.md)
describes the package and release entrypoints.

## Code, evidence, and manuscript

- Match the Python 3.12 environments in the [experiment guide](docs/EXPERIMENTS.md#provision-the-two-environments).
  Use its research lock for scientific checks and the separately pinned Template
  checkout for rendering.
- Edit the paper in [`docs/manuscript/`](docs/manuscript/README.md), following its
  guide and the [build contract](docs/MANUSCRIPT.md). The root `manuscript/`
  folder holds only a pointer for links to earlier releases.
  Trace numerical claims through the registered evidence and
  [source binding ledger](evidence/manuscript_bindings.json).
- Keep every published tag, its release receipt under [`evidence/`](evidence/)
  and its edition assets intact; the latest published release is v0.20.0
  ([receipt](evidence/release_0_20_0.json)). The [release check](scripts/verify_release.py)
  verifies the retained inputs and assets. Use the
  [edition verifier](scripts/verify_editions.py) on fresh PDF, offline HTML,
  and Word exports when manuscript inputs change.

## Checks before review

- For navigation changes, resolve local links and heading anchors against the
  tracked tree. Record the exact source revision and verification scope.
- For changes to analysis, authored manuscript sources, bindings, or released
  outputs, follow the documented numerical and source-binding checks and
  render all three formats in the pinned environments. Include the new
  source-bound verification record in the review.
