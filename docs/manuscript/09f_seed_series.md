## Paired training cohorts {#sec:four-cohorts}

The pretrained decoders above hold model weights fixed as language varies. We repeated the small-decoder experiment with {{SER_FRESH}} additional initializations, holding the training and evaluation corpus fixed as weights vary. The study crossed each seed with the registered training arms ({{SER_ARMS}}). Within each seed all arms shared initial parameters and minibatch schedules. Reloading all {{SER_CKPT}} checkpoints from {{SER_FITS}} fits reproduced {{SER_EVAL}} train and held-out evaluations. A seed contributes one endpoint difference on the common {{SER_TEST}} evaluation prompts.

In the new cohort, a geometrically trained chart improved held-out field discrepancy for {{SER_ORD_GEO}} seeds against ordinary training and {{SER_SHUF_GEO}} against shuffled targets. For the {{SER_PRIMARY_N}} registered accuracy outcomes the mean field-minus-reference differences were {{SER_ORD_FRESH}} and {{SER_SHUF_FRESH}} percentage points, with Holm-adjusted sign references of {{SER_ORD_HOLM}} and {{SER_SHUF_HOLM}}. The comparison includes each new seed regardless of which arm won. The cohort means and paired intervals in [@tbl:four-cohorts] show how the difference varies across initializations. The individual seed differences appear in [@fig:seed-series].

::: {.proposition #prop:count-lattice title="Exact paired sign counts on a common test set"}
Let $d_j$ be the integer difference in correct-answer counts of the $j$th seed for two arms evaluated on the same number of cases. With $n_0(0)=1$ and zeros elsewhere, the recursion below counts every sign assignment producing total $y$, including repeated totals.
:::

$$
n_j(y)=n_{j-1}(y-d_j)+n_{j-1}(y+d_j).
$$ {#eq:count-lattice}

Each assignment to the first $j-1$ seeds has precisely two extensions, which proves [@prop:count-lattice] by induction. A zero difference doubles its multiplicity. Summing both tails at or beyond the observed absolute total gives the exact sign reference conditional on sign symmetry. Integer arithmetic eliminates floating-point tie ambiguity. The coefficient table accounts for {{SER_SIGNS}} assignments in the pooled series.

Across all {{SER_N}} seeds the ordinary and shuffled comparisons averaged {{SER_ORD_POOL}} and {{SER_SHUF_POOL}} percentage points with one vote per seed. Deleting each complete cohort in turn gave {{SER_ORD_LO}} to {{SER_ORD_HI}} and {{SER_SHUF_LO}} to {{SER_SHUF_HI}} points. These ranges describe the influence of the collected seed batches. All batches reused the same test corpus. Inference across lexical materials requires a material-level design. The crossed experiment varies authored clues and formats explicitly [@clark1973].
