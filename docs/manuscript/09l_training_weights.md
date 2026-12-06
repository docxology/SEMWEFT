## How much weight should the field receive during training? {#sec:training-weights}

An auxiliary field can improve prediction because its labels carry information or because an extra loss changes optimization. Measuring only the gain over ordinary language modeling conflates these mechanisms. We trained on the fixed grammar corpus with coefficients {{WT_DOSES}}. At each coefficient we trained a decoder with correct field labels and another with labels shuffled within the minibatch. A common ordinary decoder supplied the baseline for each seed. The {{WT_SEEDS}} seeds of the weight cohort, distinct from those of the grammar-transfer cohort in [@sec:training-transfer], generated {{WT_FITS}} training runs. The optimizer, initialization, minibatches and update budget were paired. All checkpoints were scored on the same {{WT_LOW_N}} legacy and {{WT_NEW_N}} new grammar examples.

::: {.definition #def:weight-specificity title="Label-specific benefit at a training coefficient"}
For seed $i$, coefficient $\lambda$ and a fixed prompt panel, let $\Gamma_i(\lambda)$ denote the update-integrated accuracy with correct labels minus that with shuffled labels on that panel, using the interpolation in [@eq:budget-gain]. For adjacent tested coefficients $\lambda<\lambda'$, the paired change in that benefit is
:::

$$
\Delta\Gamma(\lambda,\lambda')=\frac{\sum_{i\in G} [\Gamma_i(\lambda')-\Gamma_i(\lambda)]}{\lvert G\rvert},
$$ {#eq:weight-increment}

where $G$ is the set of matched seeds. This difference tests the effect of increasing the strength assigned to correct geometry beyond changes attributable to a shuffled objective at the same strength. Its interpretation is conditional on the specified geometry, optimizer and prompt frames.

On the new panel, the label-specific accuracy gains were {{WT_SPEC}} percentage points in ascending coefficient order. The adjacent changes were {{WT_STEPS}} percentage points, with whole-seed percentile intervals in parentheses and Holm-adjusted sign references {{WT_P}}, respectively. Both intervals include the null. The legacy gains followed a different sequence, {{WT_LEGACY}} percentage points. The observations support reporting the full coefficient curve by panel. They leave the choice of an optimal coefficient unresolved. [@fig:training-weights; @tbl:training-weights; @tbl:weight-adjacency]
