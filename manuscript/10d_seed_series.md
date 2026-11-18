## A fourth paired training cohort {#sec:four-cohorts}

The pretrained decoders above hold model weights fixed as language varies. We repeated the small-decoder experiment with {{SER_FRESH}} additional initializations, holding the training and evaluation corpus fixed as weights vary. The study crossed each seed with ordinary continuation training, field training, classifier supervision and shuffled field targets. Within each seed all arms shared initial parameters and minibatch schedules. Reloading all {{SER_CKPT}} checkpoints from {{SER_FITS}} fits reproduced {{SER_EVAL}} train and held-out evaluations. A seed contributes one endpoint difference on the common {{SER_TEST}} evaluation prompts.

| Cohort | Seeds | Field minus ordinary (pp) | Field minus shuffled (pp) |
|:---|---:|---:|---:|
{{SER_TABLE}}

: Paired full-vocabulary accuracy differences at the final saved update, with whole-seed percentile intervals. Each cohort uses the same four-arm experiment. {#tbl:four-cohorts}

In the new cohort, a geometrically trained chart improved held-out field discrepancy for {{SER_ORD_GEO}} seeds against ordinary training and {{SER_SHUF_GEO}} against shuffled targets. For the two registered accuracy outcomes the mean gains were {{SER_ORD_FRESH}} and {{SER_SHUF_FRESH}} percentage points, with Holm-adjusted sign-reference probabilities of {{SER_ORD_HOLM}} and {{SER_SHUF_HOLM}}. The comparison includes each new seed regardless of which arm won. The intervals vary materially by cohort [@fig:seed-series].

::: {.proposition #prop:count-lattice title="Exact paired sign counts on a common test set"}
Let $d_s$ be the integer difference in correct-answer counts for two arms evaluated on the same number of cases. With $C_0(0)=1$ and zeros elsewhere, the recursion below counts every sign assignment producing total $t$, including repeated totals.
:::

$$
C_s(t)=C_{s-1}(t-d_s)+C_{s-1}(t+d_s).
$$ {#eq:count-lattice}

Each assignment to the first $s-1$ seeds has precisely two extensions, which proves [@prop:count-lattice] by induction. A zero difference doubles its multiplicity. Summing both tails at or beyond the observed absolute total gives the exact sign reference conditional on sign symmetry. Integer arithmetic eliminates floating-point tie ambiguity. The coefficient table accounts for {{SER_SIGNS}} assignments in the pooled series.

Across all {{SER_N}} seeds the ordinary and shuffled comparisons averaged {{SER_ORD_POOL}} and {{SER_SHUF_POOL}} percentage points with one vote per seed. Deleting each complete cohort in turn gave {{SER_ORD_LO}} to {{SER_ORD_HI}} and {{SER_SHUF_LO}} to {{SER_SHUF_HI}} points. These ranges describe the influence of the collected seed batches. All batches reused the same test corpus. Inference across lexical materials requires a material-level design. The crossed experiment varies authored clues and formats explicitly [@clark1973].
