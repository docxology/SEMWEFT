# Working on the SEMWEFT manuscript

Begin with the [source editing guide](README.md#edit-a-page). The numbered pages
determine the reading order. This guidance stays in the source checkout and the
renderer excludes it from the editions.

- Trace measured values and result-dependent wording through the [binding ledger](../../evidence/manuscript_bindings.json).
  Follow the [measurement-to-text workflow](../MANUSCRIPT.md#from-a-measurement-to-a-paragraph)
  for tokens, reviewed literals, and dependent evidence.
- Change figure headings, captions, and alternative text in the
  [figure catalog](../../data/figure_catalog.toml). Use the source guide to find
  the generators for the notation supplement, cover, and graphical abstracts.
- After changing an authored or generated manuscript input, follow the
  [current edition build](README.md#build-a-current-edition). Run the numerical
  and source-binding checks, then verify fresh PDF, offline HTML, and Word
  editions in the pinned environments. Include the source-bound verification
  record in the review.
- Verify previously published documents from their release checkout using the
  [release check](README.md#check-the-published-edition). Preserve the source
  bound to each tag and the recorded edition assets.
