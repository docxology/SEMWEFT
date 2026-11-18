# Generalization across clue vocabularies and presentation families {#sec:lexical}

The matched-decoder study reused a small set of disambiguating clauses across presentation families [@sec:cross-transfer]. A successful family deletion could therefore leave the same lexical evidence in almost every remaining observation. In this experiment, {{LEX_FAMILIES}} authored formats crossed {{LEX_CLAUSES}} distinct English clauses for {{LEX_WORDS}} anchor words. Each word had {{LEX_TRAIN_CLUES}} fitting clue pairs and {{LEX_HELD_CLUES}} held-out clue pairs. A clue pair consists of one concrete situation for each sense, such as the two situations involving borrowers negotiating credit terms and erosion stripping sediment from a riverbend. Within a word, the fitting and held-out clauses shared no lowercased content-word type after removal of the registered function words. Inflectional relatives, shared meanings and overlapping subword tokens remain possible. Both models saw the identical {{LEX_N}} input strings, including both permutations of the answer list.

Only the intersection of fitting formats and fitting clue pairs determined the chart. We fitted PC1 separately for each model, word and cut, after applying the model's final normalization to the lexical-anchor state. Each lexical context entered this fit once. The training sense means oriented the axis and the training coordinate standard deviation set its units. Let $z_{fcs}$ be the resulting anchor coordinate at format $f$, clue pair $c$ and sense $s$. The paired gap and its cell mean are

$$
g_{fc}=z_{fc1}-z_{fc0},\qquad \bar g=\frac{1}{\lvert F\rvert\,\lvert C\rvert}\sum_{f\in F}\sum_{c\in C}g_{fc}.
$$ {#eq:lexical-gap}

For each of the four factorial cells, we evaluated [@eq:lexical-gap] along with matched-pair concordance and the original peak criterion at a bandwidth of {{LEX_WIDTH}} training SD. A robust match required exactly two sense-associated prominent maxima in the complete cell and after removal of each single format and each single clue pair. Uncertainty in the terminal mean gap uses a crossed bootstrap that resamples formats and clue pairs independently and retains every selected intersection [@owen2007crossed]. The reported percentile interval enumerates all {{LEX_BOOT}} ordered draws from these observed levels with the chart fixed. We also flipped signs synchronously over each format or, separately, over each clue pair. The two conditional references use different exchangeability assumptions. Each has only {{LEX_MASKS}} assignments, which limits its resolution.

| Format / clue | Qwen robust words | SmolLM2 robust words | Qwen order flips | SmolLM2 order flips |
|:---|---:|---:|---:|---:|
{{LEX_TABLE}}

: Terminal peak recovery and final pair-preference changes by transfer regime. The last two columns compare the two orders of the displayed alternatives on identical base texts. Counts in the fitting cell are in-sample. {#tbl:lexical-crossing}

Across the doubly held-out texts, {{LEX_ROBUST}} of the {{LEX_WORDS}} words retained robust peaks in both models [@tbl:lexical-crossing]. Qwen's *bat* coordinate had {{LEX_BATA}} prominent maximum at the registered scale. Its {{LEX_BATR}}/{{LEX_BATN}} matched sense gaps still agreed with the training direction, and the mean gap was {{LEX_BATG}} SD (crossed bootstrap interval {{LEX_BATL}} to {{LEX_BATH}} SD). SmolLM2 retained two robust *bat* peaks. Across all doubly held-out words, the oriented comparisons agreed with training in {{LEX_QWEN_ALIGNED}}/{{LEX_QWEN_PAIRS}} Qwen pairs and {{LEX_SMOL_ALIGNED}}/{{LEX_SMOL_PAIRS}} SmolLM2 pairs. The separate two-sided format and clue sign references each gave $p={{LEX_P}}$ for these terminal word-level gaps. Within-context sense separation can therefore persist when smoothing yields a single maximum in the estimated density. This statement concerns the finite, balanced set of English scenarios and presentation formats in the experiment [@fig:lexical-generalization].

## Moving the answer options after the anchor

Each lexical context was measured under both answer orders. This counterfactual targets an established sensitivity of multiple-choice evaluations [@pezeshkpour2024]. At each decision cue we read the actual logits of the two token alternatives in a fixed semantic order. Write $d_0$ for the first-minus-second token logit difference when the first token is offered first, and $d_1$ for the same difference with the options reversed. The order-averaged margin $u$ and signed order displacement $v$ obey

$$
u=(d_0+d_1)/2,\qquad v=(d_0-d_1)/2,\qquad d_0d_1=u^2-v^2.
$$ {#eq:lexical-order}

::: {.corollary #prop:lexical-order-flip title="Strict option-order reversal"}
With nonzero margins in both option orders, the preferred semantic token changes exactly when $|v|>|u|$. Equality puts at least one variant on a decision tie.
:::

Equation [@eq:lexical-order] follows by multiplying $u+v$ and $u-v$. Qwen's mean absolute first-to-second order shift on the doubly held-out texts was {{LEX_QWEN_ABSHIFT}} nats and its mean absolute order-averaged margin was {{LEX_QWEN_CENTER}} nats. The corresponding SmolLM2 values were {{LEX_SMOL_ABSHIFT}} and {{LEX_SMOL_CENTER}} nats. Qwen favored the designated token on {{LEX_QWEN_CORRECT}}/{{LEX_QWEN_EVAL}} inputs, and SmolLM2 on {{LEX_SMOL_CORRECT}}/{{LEX_SMOL_EVAL}}. Swapping the list reversed {{LEX_QWEN_FLIPS}}/{{LEX_QWEN_ORDER_N}} and {{LEX_SMOL_FLIPS}}/{{LEX_SMOL_ORDER_N}} paired decisions, respectively. The pre-list anchor residual was identical in both orders at every measured cut. The output change therefore occurs downstream of an unchanged lexical anchor in this controlled comparison.
