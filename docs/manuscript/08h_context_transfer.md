## Fresh contexts and replacements at intermediate layers {#sec:context-transfer}

Does the late fiber effect survive a change in every prompt family, contextual clue and answer vocabulary? We held the target senses fixed and wrote {{CT_PROMPTS}} new texts per pretrained decoder. Each noun had {{CT_PAIRS}} fresh token pairs and both printed orders. The held evaluation crossed {{CT_FAMILIES}} unseen prompt formats with {{CT_CLUES}} unseen paired clues. We fitted lexical coordinates on calibration prefixes and measured the same peak rule at every native cut. Repeated endings shared their lexical observation. {{CT_PASSES}} of {{CT_PANELS}} full terminal panels passed. For *seal*, removing a format and clue together retained the match in {{CT_QWEN_SEAL_JOINT}} of {{CT_OMISSIONS}} cases in {{MODEL_QWEN}} and {{CT_SMOL_SEAL_JOINT}} in {{MODEL_SMOL}}. The fresh wording restored a full-panel result that had failed in the later crossed materials [@sec:material-crossing].

::: {.definition #def:context-suffix title="Donor-arm contrast in receiver context"}
Let $L_{r,k}(h)$ denote the final intended-minus-alternative logit margin obtained by replacing the last cue state of receiver $r$ at cut $k$ with $h$ and running the decoder suffix. For treatment $a$, compare a source with the opposite intended sense to a source with the receiver's sense.
:::

$$
D^a_{r,k}=L_{r,k}(h^a_{\mathrm{opp}})-L_{r,k}(h^a_{\mathrm{same}}).
$$ {#eq:context-suffix-contrast}

The fiber treatment removes the donor displacement along the calibration plane and gives the remaining directions equal length. The whole-state treatment inserts the actual donor cue state at its natural length. Both run in the receiver context and output the same pair of token scores. Their difference in effect size reflects changes in both direction and displacement length. It cannot isolate a contribution from the displayed plane by subtraction. An identity replacement checks the hook. At the terminal cut the whole-donor result can also be checked against the intact donor's own logits, since no earlier recipient tokens enter the remaining readout [@geiger2021; @makelov2023; @zhang2024patch].

For {{MODEL_QWEN}} *bat*, the mean fiber contrasts were {{CT_BAT_SERIES}} nats from the earliest tested cut to the terminal cut. At the terminal cut the matched arms chose opposite strict winners in {{CT_BAT_FLIPS}} of {{CT_BAT_CASES}} cases. A negative margin contrast measures a reduction in the intended token's advantage. Counting cases whose preference actually reverses gives a separate, decision-level result [@tbl:context-edits; @fig:context-transfer].
