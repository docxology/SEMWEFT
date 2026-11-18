## When a pair separates inside a single peak {#sec:geometry-specificity}

For each anchor the same held-out family and clue identify a matched pair of sense contexts. This pairing makes it possible to ask whether a sense cue consistently moves the coordinate, even when the two sets of coordinates overlap. The distinction has a simple population example.

::: {.corollary #prop:paired-unimodality title="Perfect paired ordering within a unimodal field"}
Let $U$ be Gaussian with variance $\sigma^2$. Define the paired coordinates $Z_-=U-a$ and $Z_+=U+a$, with equal marginal weights. For $0<a\leq\sqrt{\sigma^2+\ell^2}$, every paired difference is positive and the marginal field smoothed with a Gaussian kernel of width $\ell$ has one mode.
:::

Subtracting the coordinates gives $Z_+-Z_-=2a$ for each realization. Marginalizing over the two senses gives the equally weighted Gaussian mixture in [@eq:bifurcation], translated by the mean of $U$. Its unique maximum in the stated range proves [@prop:paired-unimodality]. The example explains how these two measurements can coexist. The empirical analysis estimates its density directly from the observed anchor coordinates.

| Anchor | Modes, Q / S | Natural fiber, Q / S | Equal-length fiber, Q / S |
|:---|:---:|---:|---:|
{{MATCH_TABLE}}

: Terminal anchor modes and matched donor specificity on the same doubly held-out prompts. Q denotes Qwen and S denotes SmolLM2. The last two columns give the mean change in the recipient's final intended-token margin, opposite-sense donor minus same-sense donor, in nats. The mode counts use the anchor token. Edits act on the later answer cue. {#tbl:matched-geometry-donor}

Qwen's *bat* had {{LEX_BATA}} mode at the reference width. The training-oriented paired gap was {{LEX_BATG}} training standard deviations, with the expected direction in {{LEX_BATR}} of {{LEX_BATN}} pairs. Across words, an equal-length opposite-sense fiber transfer produced a lower terminal intended-token margin in {{MATCH_QWEN_NEG}} of {{LEX_WORDS}} Qwen contrasts and {{MATCH_SMOL_NEG}} of {{LEX_WORDS}} SmolLM2 contrasts [@tbl:matched-geometry-donor]. The pooled SmolLM2 estimate ranged from {{MATCH_SMOL_FAM_LO}} to {{MATCH_SMOL_FAM_HI}} nats after deleting one held-out family. A paired coordinate gap, a peak count and a response to a hidden-state edit therefore answer empirically distinct questions. The design supports comparisons within each fitted chart, word and model. It supplies six word-level observations for a proposed relation between map shape and donor specificity.
