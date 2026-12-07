# Scope and later versions

This edition measures decoder states and token scores against authored senses in two model families. The analyses below are outside its scope and are planned for a later version. The Scope section of the paper states the same boundary. Completed studies are described in [training stage and controls](TRAINING_STAGE.md) and [anchor patching, a second family and a preselected weight](ANCHOR_AND_FAMILY.md).

## To do in a later version

| Cost | Analysis or control | Decision it informs |
|---|---|---|
| Other batteries | Replay the remaining batteries with raw states retained, and add a third model family. | Whether the training-stage result holds beyond two families and two batteries |
| New evaluation | Hold an independently authored or corpus-sampled set of uses and lemmas out of all design iterations. Stratify homonymy, related polysemy, sense dominance and part of speech. Use WiC where its labels fit. | Whether the conclusions travel beyond eight selected English nouns and single-token answer words |

- **Comparison with human judgments.** The paper makes no comparison with human judgments and needs none for its conclusions. A later version could compare the measured separations and margins with graded relatedness judgments such as RAW-C.
- **Public archive.** Done for v0.20.0: the repository is public as [docxology/SEMWEFT-public](https://github.com/docxology/SEMWEFT-public), and the release is archived on Zenodo with version DOI [10.5281/zenodo.24910334](https://doi.org/10.5281/zenodo.24910334) and concept DOI [10.5281/zenodo.24910333](https://doi.org/10.5281/zenodo.24910333). [CITATION.cff](../CITATION.cff) carries both. The availability paragraph in `docs/manuscript/11_scope.md` still states the private status at the time of writing; replace it with the versioned software citation in the next rendered release.

## Known presentation gaps

- **Notation.** The chart basis is *V* with projector *P* = *VV*ᵀ, and a subscript on *P* names the rank, cut or fixed frame of its chart. Chart coordinates are *b* and fiber coordinates *z*, every bandwidth is ℓ, the optimizer step is τ, a raw residual is *h*, a head input after the final normalization is *x*, and every fitted sample brings its own center: h̄ for the chart construction, h̄ₖ for a cut in transport and x̄ for the head-input mean. The identity inside projector complements is `I_N`, which leaves `I` for the peak indicator alone. `U` is the head-difference matrix; `D` is a difference of final logits in nats, margins included; `Λ` a Lipschitz constant; ξ a dose with mean-value point ξ*; `γ_j` a reciprocal terminal RMS; `E_ij` a chord departure; and `R` the robustness criteria (survival under family deletion, the joint two-model rule and the crossed retention fraction). Sets of formats, clue pairs and retained samples are the calligraphic F, C and S. *G* stays a set of whole families or seeds, *A* the chart score, *N* the residual width and lowercase *n* a count.
- **Front matter.** The three graphical-abstract pages still follow the cover. Moving them beside the sections they illustrate needs the PDF, Word and HTML writers and the edition verifier to accept graphical pages outside the front matter.
