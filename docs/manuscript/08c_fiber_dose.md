## Scaling a matched fiber edit {#sec:fiber-dose}

How much of a full-strength edit must a decoder receive before its preferred continuation changes? A successful endpoint substitution gives little information about the path to that endpoint. Activation addition varies a residual-stream coefficient to control generation [@rimsky2024]. Patching studies show that the measured effect also depends on the intervention and the response variable [@zhang2024patch]. Here each recipient keeps its prompt, its cue position and its chart coordinates. We vary only the length of the displacement toward an individual donor. We measure both final token logits at each sampled length.

We registered {{DOSE_WORD_LIST}} with fresh format–clue crossings and the token contrasts {{DOSE_CHOICE_LIST}}. Each checkpoint read {{DOSE_PROMPTS}} texts. The crossing of unseen formats and unseen clues supplied {{DOSE_RECIPIENTS}} recipients per checkpoint. At the answer cue we fitted each chart exclusively on the calibration crossing. At cuts {{DOSE_QWEN_CUTS}} in {{MODEL_QWEN_SHORT}} and {{DOSE_SMOL_CUTS}} in {{MODEL_SMOL_SHORT}}, a recipient received a same-sense or opposite-sense displacement from the same alternative clue index. We removed its projection onto the cue chart, shortened both vectors to the smaller available length, and scaled both by the dose. The edits used the registered fractions {{DOSE_GRID}}. The later blocks and final normalizer propagated every edited state to the vocabulary head.

::: {.definition #def:dose-chord title="Paired dose contrast and chord departure"}
For recipient $i$ and alternate clue $j$, let $m_{ija}(\xi)$ be the intended-minus-alternative logit after scaling donor direction $a$ by dose $\xi$. Let $o$ and $s$ denote the opposite- and same-sense directions. The contrast and its departure from endpoint interpolation are
:::

$$
D_{ij}(\xi)=m_{ijo}(\xi)-m_{ijs}(\xi),\qquad
E_{ij}(\xi)=D_{ij}(\xi)-(1-\xi)D_{ij}(0)-\xi D_{ij}(1).
$$ {#eq:dose-chord}

At each dose we average $D_{ij}$ over matched recipient–clue pairs. We report both the mean signed $E_{ij}$ and the mean of its absolute value. Opposing bends can cancel in the signed mean. A strict preference reversal requires opposite nonzero intended margins for the arms at the same dose. A tie stays in the denominator and is recorded separately. Each joint omission removes a held format and a held clue, including that clue wherever it served as a donor.

::: {.proposition #prop:dose-curvature title="Curvature required by a chord departure"}
If a paired contrast $D$ is twice continuously differentiable on the closed dose interval, then for every interior dose $\xi$ there is a dose $\xi^\ast$ between the endpoints at which [@eq:dose-curvature] holds.
:::

$$
E(\xi)=-\tfrac{1}{2}\xi(1-\xi)D''(\xi^\ast).
$$ {#eq:dose-curvature}

To see this, subtract the endpoint line from $D(\xi')$, then subtract $E(\xi)\xi'(1-\xi')/[\xi(1-\xi)]$. The resulting function of $\xi'$ vanishes at both endpoints and at $\xi$. Applying Rolle's theorem twice gives the identity. A nonzero departure therefore supplies a lower bound on the maximum absolute curvature along the contrast path. A small value at the sampled doses leaves open what happens between them. Integrated gradients instead decomposes a score change by accumulating derivatives along a specified path [@sundararajan2017]. The observations here are finite changes in the output logits themselves.

Even at the last block a straight edit in the raw residual can give a curved logit response. For a terminal state $h$, a fixed displacement $v$, RMS scale vector $g$, head-row difference $w$, width $N$, stabilizer $\epsilon$ and pair bias $\beta$, RMS normalization gives

$$
m(\xi)=\beta+\frac{(w\odot g)^\top(h+\xi v)}
 {\sqrt{\epsilon+(\|h\|^2+2\xi\langle h,v\rangle+\xi^2\|v\|^2)/N}}.
$$ {#eq:terminal-dose}

The numerator is affine in the dose and its normalizing scale depends on the dose [@rmsnorm2019]. Using the actual head rows and terminal states, [@eq:terminal-dose] reconstructed {{DOSE_RAY_LOGITS}} sampled target logits along {{DOSE_RAY_TOTAL}} matched arm paths. The maximum absolute errors were {{DOSE_RAY_QWEN_ERROR}} nats in {{MODEL_QWEN_SHORT}} and {{DOSE_RAY_SMOL_ERROR}} nats in {{MODEL_SMOL_SHORT}}. The terminal atlas evaluates the same formula between observed doses. At earlier cuts the remaining attention and feed-forward blocks also act on the displacement. A bend alone does not locate the operation that produced it.

{{DOSE_RESULT_SUMMARY}} {{DOSE_CURVATURE_SUMMARY}} The full-dose contrast, omission range, largest sampled mean absolute departure and arm-reversal count are given for every word and cut in [@tbl:dose-effects]. The atlas retains the sense-ordered logits behind each measured contrast [@fig:fiber-dose].

{{DOSE_REVERSAL_SUMMARY}}

The anchor analysis used a single observation for each distinct pre-option prefix at each native cut. We oriented and scaled each word's axis on calibration states and reran the registered mode rule under material deletion. {{DOSE_PEAK_SUMMARY}} The earlier and fresh terminal decisions appear side by side in [@tbl:dose-peaks]. They concern a lexical anchor measured before the model sees the answer choices. The dose curves concern the later cue where the model assigns logits to those choices.
