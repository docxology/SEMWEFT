## Accuracy across the training budget {#sec:training-budget}

An endpoint accuracy comparison answers what a model achieved by the last saved update. A training-budget comparison gives weight to earlier behavior as well. We registered {{BUD_N}} new seeds, the budget cohort, fitted {{BUD_FITS}} decoders to the same fixed corpus, and independently reloaded {{BUD_RELOAD}} checkpoints. The recorded updates were {{BUD_UPDATES}}. Each paired arm used the same initial weights, minibatch schedule, and {{BUD_EVAL}} held examples within its seed. This design follows the repeated-measure principle of first defining a meaningful within-unit summary and then analyzing those summaries across independent units [@matthews1990].

::: {.definition #def:budget-gain title="Gain averaged over the update budget"}
Let $\delta_{ij}$ be a paired difference in the fraction of held examples answered correctly by seed $i$ at update $\tau_j$, for saved updates $\tau_0<\dots<\tau_n$. The normalized integral of its piecewise-linear interpolant is
:::

$$
\Gamma_i=\frac{\sum_{j=1}^{n}(\tau_j-\tau_{j-1})(\delta_{i,j-1}+\delta_{ij})}{2(\tau_n-\tau_0)}.
$$ {#eq:budget-gain}

A long gap between checkpoints contributes proportionally more weight than a short gap. The estimand averages the stipulated interpolant over the registered update interval. It does not measure unobserved fluctuations between saved states. The sign reference flips each seed's entire paired trajectory together. The percentile interval likewise resamples whole seeds. Holm adjustment covers the prespecified reference objectives.

Relative to ordinary and shuffled-label training, respectively, the field objective changed update-averaged accuracy by {{BUD_ORDINARY_GAIN}} and {{BUD_SHUFFLED_GAIN}} percentage points. The corresponding endpoint gains were {{BUD_ORDINARY_END}} and {{BUD_SHUFFLED_END}} points. The adjusted sign-reference values were {{BUD_ORDINARY_P}} and {{BUD_SHUFFLED_P}}. [@tbl:budget-gains] includes the historical endpoint synthesis over {{BUD_POOL}} seeds. Only the budget cohort contributes to the registered update-budget comparisons.
