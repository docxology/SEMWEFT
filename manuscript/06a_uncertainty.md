## How many observations support a comparison? {#sec:uncertainty}

The semantic map records 428 held-out prefixes. They belong to 16 passages in four authored families. Adjacent prefixes share most of their input, and two passages built from one template share its syntax. Counting prefixes measures occupation with each observed visit weighted equally. Generalizing to a new template requires replication across templates. The unit changes again for the training intervention, where every checkpoint along a seed's trajectory inherits its initialization and training data. This distinction between observations and experimental replication also arises in the design of field experiments [@hurlbert1984]. We retain each family, seed and edit fixture as a block in the comparisons below.

For the *bank* probe, each held-out family supplied four passages. The probe identified all four senses in each family. At the later decision cue the decoder identified three of four senses for the prose repair family and two of four in each remaining family. The mean within-family accuracy gap was 43.75 percentage points. Dropping one entire family gives gaps from 41.67 to 50.00 points. These values compare two readouts at their specified token positions on the authored task. The Python docstring family also shows why adding an axis can have a local cost. Its mean absolute hidden contribution to the cue log-odds rose from 1.048 to 1.462 nats in the two-axis chart. The finance-minus-geography readout has signed contributions, so loss of cancellation can increase an individual residual.

### Matched training runs and deterministic edit fixtures

For each comparison let $d_g$ denote the candidate outcome minus the reference outcome on block $g$. The two-sided sign-flip reference counts every assignment of signs to the observed magnitudes, including ties at the observed statistic,

$$
p_{\pm}=2^{-G}\sum_{s\in\{-1,1\}^{G}}
\mathbf{1}\!\left\{\left|\sum_{g=1}^{G}s_g d_g\right|
\geq \left|\sum_{g=1}^{G}d_g\right|\right\}.
$$ {#eq:paired-sign}

Equation [@eq:paired-sign] gives a null probability when the paired differences have a joint null distribution invariant to independent sign changes, as under independent, symmetric, zero-centered differences [@winkler2014]. The experiments used fixed arm definitions and evaluated both arms within each block. We report this fraction as a sensitivity reference conditional on the observed magnitudes. A deletion range answers a separate question by recomputing the arithmetic mean after dropping each block in turn. It measures dependence on the included blocks and has no nominal confidence level.

At step 1,024, field training increased mean held-out continuation accuracy by 16.25 percentage points over ordinary training. Each leave-one-seed-out mean remained positive (13.67 to 22.27 points). Four of the 32 possible sign assignments gave an absolute contrast at least as large. Against shuffled training, the mean gain was 2.50 points, with a deletion range of $-0.78$ to $9.38$ and a reference fraction of $24/32$. The same field–shuffled comparison decreased field MMD$^2$ by 0.316, while increasing all-token negative log likelihood by 0.073 nats. Directional agreement between target geometry, continuation accuracy and overall predictive loss therefore depends on the endpoint. Five seeds give a smallest possible nonzero two-sided fraction of $2/32$. The twelve recorded comparisons share runs and endpoints. We report all of them descriptively, with no multiplicity-adjusted discovery claim. The source records' seed-bootstrap intervals resample the same five whole pairs and also condition on this corpus.

For the twelve edit fixtures, the apply-minus-suppress contrast used the same correct and foil letter within each pair. Its mean was $+0.0442$ nats, with $1{,}282/4{,}096$ sign assignments at least as extreme and a leave-one-fixture-out range of $+0.0165$ to $+0.0585$ nats. Applying the first edit changed final contract failure to success in two fixtures and success to failure in three. The paired difference in success was thus $-1/12$, even though the mean log-odds shift was positive. The finite fixture effects can be observed directly because both counterfactual files were evaluated. A population statement about new repositories would need a sampling design covering those repositories.

### Which portion of a heatmap has support from multiple families?

At location $u$ normalize each held-out prefix's Gaussian weight to $w_i(u)$. A family with many visits near $u$ can contribute most of the local mass. Summing weights within families gives a second, coarser concentration measure,

$$
W_g(u)=\sum_{i\in g}w_i(u),\qquad
N_{\mathrm{eff,P}}(u)=\frac{1}{\sum_i w_i(u)^2},\qquad
N_{\mathrm{eff,F}}(u)=\frac{1}{\sum_g W_g(u)^2}.
$$ {#eq:family-support}

With four equally weighted families, $N_{\mathrm{eff,F}}$ equals four. It approaches one when one family dominates. Equation [@eq:family-support] describes the composition of kernel weights. Serial dependence remains within each prefix path. We retain cells with at least five effective prefixes, two effective families and at least 2% of the peak grid density. The smoothing bandwidth is 0.14, 0.28 or 0.56 times the training-prefix standard deviation on each retained axis. All widths share the same training-derived domain, padded by 0.28 standard deviations at each end. Both grid resolutions use cell centers on that domain. We average squared changes in local intensity over four whole-family deletions and over the originally supported cells, weighting cells by original density, then take the square root. This reports instability in nats on the part of the map being interpreted.

At 81 cells per axis, the reference bandwidth of 0.28 supported 67.9% of the 1D interval and 98.9% of its in-domain mass. On the 2D chart the same criterion supported 13.0% of its area and 89.5% of the mass. The respective family-deletion RMS changes were 0.291 and 0.401 nats. Across the three 2D bandwidths, supported area increased from 6.1% to 24.5%, supported mass from 75.3% to 95.4%, and deletion RMS fell from 0.468 to 0.323 nats. Grid refinement from 41 to 81 cells per axis changed the reference 2D area fraction by 0.27 percentage points. The midpoint estimates of total in-domain probability at the finer resolution ranged from 0.998 to 1.000 across all six width and dimension combinations. Smoothing spreads the influence of observed visits across more of the domain. Locally smooth color can therefore coexist with little evidence for extrapolation. The contrasts and coverage measures appear together in [@fig:uncertainty].
