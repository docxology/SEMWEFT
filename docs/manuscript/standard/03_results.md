# Results and trackable outputs

The released version `0.21.0` includes three editions under `editions/`: the PDF `SEMWEFT.pdf`, the editable Word document `SEMWEFT.docx`, and the portable offline HTML reader starting at `editions/html/index.html`, with three graphical abstracts on pages 2-4. The recorded edition checksums are in `editions/SHA256SUMS`, and the release receipt is [../../evidence/release_0_21_0.json](../../evidence/release_0_21_0.json). The v0.20.0 archive is on Zenodo at version DOI `10.5281/zenodo.24910334` and concept DOI `10.5281/zenodo.24910333`.

The compact evidence records include the study results summarized in the paper: planar modes, component interactions and terminal normalization, angular fields, material crossing, fresh-context transfer, fiber dose, factorial vocabulary crossing, peak stability, seed series, training budgets, training weights, and anchor/family validation. Each result's denominator and measurement unit are documented in its study guide under `docs/` and bound in `evidence/manuscript_bindings.json`.

Repository-standard adoption adds offline validation of the six placeholder-free summary sections and a version-consistency check; it does not re-run raw model inference or relabel any released edition. Rendered standard output stays under ignored `output/manuscript/`.
