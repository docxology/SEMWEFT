## Does a pretrained model respond to donor sense? {#sec:donor-specificity}

A fiber clamp moves the cue to its training-plane estimate. A matched donor experiment instead leaves the receiver's chart coordinates in place and substitutes a fiber observed in a different prompt. We used all {{DONOR_ROWS}} doubly held-out recipients from the crossed lexical design. The chart for each model, anchor word and residual cut was fitted on the joint training families and training clues. The receiver and both donors share the same family, anchor word and option order. For each receiver we visited all {{DONOR_ALTERNATIVES}} other held-out clue indices. Within each of those indices one donor preserves the receiver sense and one reverses it. This gave {{DONOR_PAIRS}} matched donor comparisons per model and cut. The design uses interchange interventions [@geiger2021] and reports each manipulation at its own site, direction and measurement scale [@zhang2024patch].

::: {.definition #def:matched-donor title="Matched donor specificity"}
For a recipient, compare the final intended-token logit margin under two transfers of the same component from the same alternative clue index. The two donors differ in sense. Negative specificity means the opposite-sense transfer lowered the intended margin relative to the same-sense transfer.
:::

Let $P$ project onto the raw cue chart at the chosen cut and let $B$ be $P$, $I-P$ or $I$. For receiver cue $r$, donor cue $d$, and recipient-specific downstream score $L_i$, the paired final-logit effect for opposite and same donors $d_o,d_s$ is

$$
D_{iB}=L_i\!\left(r+B(d_o-r)\right)-L_i\!\left(r+B(d_s-r)\right).
$$ {#eq:matched-donor}

Here $L_i$ includes all later decoder blocks, the model's terminal normalization and the original vocabulary head, with each prompt's earlier positions intact. We measured [@eq:matched-donor] at {{DONOR_CUTS}} registered cuts including the embedding and the final raw cue. Identical cue tokens at the embedding imply zero state displacement for these edits.

The primary test was the terminal natural fiber contrast. A secondary protocol fixed an equal-length comparison after a primary-only computation had begun and before any outcome inspection. The four accepted augmented runs began after that protocol was recorded. The earlier computation was excluded. For each donor let $v_j=(I-P)(d_j-r)$, and set $q=\min(\|v_o\|_2,\|v_s\|_2)$. Each patch adds $qv_j/\|v_j\|_2$ to the recipient, with zero displacement when $q=0$. The recorded maximum relative discrepancy between the realized pair of float32 displacement lengths was {{DONOR_DOSE_GAP}}, using a denominator floored at one model unit. This control keeps both edit directions and caps their magnitudes at the shorter observed displacement. Downstream sensitivities may vary with direction and position [@makelov2023].

| Decoder | Swapped component | Midpoint (nats) | Terminal (nats) | Delete one family | Delete one clue |
|:---|:---|---:|---:|---:|---:|
{{DONOR_TABLE}}

: Mean opposite-minus-same final intended-token margins. A family deletion removes the entire prompt format. A clue deletion removes all appearances of that clue index as a recipient or as either donor. The terminal sensitivity ranges condition on the retained anchor contrasts and fixed training frames. {#tbl:pretrained-donors}

The terminal opposite-minus-same fiber contrast remained negative on average in both models after equalizing the displacement length. Qwen retained the negative sign on {{DONOR_QWEN_NEG_WORDS}} words and after every family deletion. Only {{DONOR_SMOL_NEG_WORDS}} SmolLM2 words ({{DONOR_SMOL_NEG_NAMES}}) retained a negative mean. Its family-deletion range crosses zero, so the pooled directional result depends on the selected prompt formats. An exploratory joint deletion removed one family and one clue block together, including every donor use. The equal-length effect remained negative in {{DONOR_QWEN_JOINT_NEG}} of {{DONOR_JOINT_N}} such deletions for Qwen and {{DONOR_SMOL_JOINT_NEG}} for SmolLM2. In both models the chart contrast produced a larger terminal reduction than the natural fiber contrast.

The largest observed reduction from a natural fiber swap occurred at Qwen block {{DONOR_QWEN_STRONG_CUT}} ({{DONOR_QWEN_STRONG_MEAN}} nats) and SmolLM2 block {{DONOR_SMOL_STRONG_CUT}} ({{DONOR_SMOL_STRONG_MEAN}} nats) among the sampled cuts [@fig:donor-specificity]. Terminal opposite-fiber transfers changed {{DONOR_QWEN_OPPOSITE_FIBER_FLIPS}}% of Qwen and {{DONOR_SMOL_OPPOSITE_FIBER_FLIPS}}% of SmolLM2 pair preferences against the corresponding intact receiver. Same-sense transfers already changed {{DONOR_QWEN_SAME_FIBER_FLIPS}}% and {{DONOR_SMOL_SAME_FIBER_FLIPS}}%. A flip rate measures sensitivity to receiving another cue. The paired margin in [@tbl:pretrained-donors] measures the additional specificity to donor sense. Both measures depend on how the chart and the donor roster were chosen.

The archived counterfactuals contain {{DONOR_LOGITS}} final token logits. Separate runs reproduced the output arrays and ordinary full-sequence hooks independently checked {{DONOR_HOOK_LOGITS}} of the logits, with maximum discrepancy {{DONOR_MATCH_GAP}}. Terminal whole-state swaps were also compared with every donor's original unmodified head.
