## How many observations support a comparison? {#sec:uncertainty}

The semantic map records {{U_PREFIX}} held-out prefixes. They belong to {{Q_TEST}} passages in {{Q_FAMILY_TEST}} authored families. Adjacent prefixes share most of their input, and two passages built from one template share its syntax. Counting prefixes measures occupation with each observed visit weighted equally. Generalizing to a new template requires replication across templates. The unit changes again for the training intervention, where every checkpoint along a seed's trajectory inherits its initialization and training data. This distinction between observations and experimental replication also arises in the design of field experiments [@hurlbert1984]. We retain each family, seed and edit fixture as a block in the comparisons below.

For the *bank* probe, each held-out family supplied {{U_FAM_SIZE}} passages. The probe recognized the annotated sense on {{U_FAM_PROBE}} passages per family. At the later decision cue the decoder preferred the designated token in {{U_REPAIR}} of {{U_FAM_SIZE}} repair passages and {{U_OTHERS}} of {{U_FAM_SIZE}} in each remaining family. The mean within-family accuracy gap was {{U_FGAP}} percentage points. Dropping one entire family gives gaps from {{U_FDEL}} points. These values compare two readouts at their specified token positions on the authored task. The Python docstring family also shows why adding an axis can have a local cost. Its mean absolute hidden contribution to the cue log-odds rose from {{U_DOC1}} to {{U_DOC2}} nats in the two-axis chart. The finance-minus-geography readout has signed contributions, so loss of cancellation can increase an individual residual.

### Matched training runs and deterministic edit fixtures

For each comparison let $d_g$ denote the candidate outcome minus the reference outcome on block $g$. The two-sided sign-flip reference counts every assignment of signs to the observed magnitudes, including ties at the observed statistic,

$$
p_{\pm}=2^{-G}\sum_{s\in\{-1,1\}^{G}}
\mathbf{1}\!\left\{\left|\sum_{g=1}^{G}s_g d_g\right|
\geq \left|\sum_{g=1}^{G}d_g\right|\right\}.
$$ {#eq:paired-sign}

Equation [@eq:paired-sign] gives a null probability when the paired differences have a joint null distribution invariant to independent sign changes, as under independent, symmetric, zero-centered differences [@winkler2014]. The experiments used fixed arm definitions and evaluated both arms within each block. We report this fraction as a sensitivity reference conditional on the observed magnitudes. A deletion range answers a separate question by recomputing the arithmetic mean after dropping each block in turn. It measures dependence on the included blocks and has no nominal confidence level.

At step {{TR_END}}, field training increased mean held-out continuation accuracy by {{TR_ACC_ORDINARY}} percentage points over ordinary training. Each leave-one-seed-out mean remained positive ({{U_ODEL}} points). {{U_OP}} of the {{U_SIGNS}} possible sign assignments gave an absolute contrast at least as large. Against shuffled training, the mean gain was {{TR_ACC_SHUFFLED}} points, with a deletion range of {{U_SDEL}} and a reference fraction of {{U_SP}}/{{U_SIGNS}}. The same field–shuffled comparison decreased field MMD$^2$ by {{TR_M_SHUF}}, while increasing all-token negative log likelihood by {{U_NLL}} nats. Directional agreement between target geometry, continuation accuracy and overall predictive loss therefore depends on the endpoint. With {{TR_N}} seeds, the two-sided reference has a minimum attainable fraction of $2/{{U_SIGNS}}$ in the absence of ties. The {{U_COMPS}} recorded comparisons share runs and endpoints. We report all of them descriptively, with no multiplicity-adjusted discovery claim. The source records' seed-bootstrap intervals resample the same {{TR_N}} whole pairs and also condition on this corpus.

For the {{EDIT_COUNT}} edit fixtures, the apply-minus-suppress contrast used the same correct and foil letter within each pair. Its mean was ${{U_EDIT}}$ nats, with {{U_EEXT}}/{{U_ESIGNS}} sign assignments at least as extreme and a leave-one-fixture-out range of {{U_EDEL}} nats. Applying the first edit changed final contract failure to success in {{U_GAIN}} fixtures and success to failure in {{U_LOSS}}. The paired difference in success was thus ${{U_FIX_DIFF_N}}/{{EDIT_COUNT}}$, even though the mean log-odds shift was positive. The finite fixture effects can be observed directly because both counterfactual files were evaluated. A population statement about new repositories would need a sampling design covering those repositories.

### Which portion of a heatmap has support from multiple families?

At location $u$ normalize each held-out prefix's Gaussian weight to $w_i(u)$. A family with many visits near $u$ can contribute most of the local mass. Summing weights within families gives a second, coarser concentration measure,

$$
W_g(u)=\sum_{i\in g}w_i(u),\qquad
N_{\mathrm{eff,P}}(u)=\frac{1}{\sum_i w_i(u)^2},\qquad
N_{\mathrm{eff,F}}(u)=\frac{1}{\sum_g W_g(u)^2}.
$$ {#eq:family-support}

With equally weighted families, $N_{\mathrm{eff,F}}$ equals their count. It approaches one when one family dominates. Equation [@eq:family-support] describes the composition of kernel weights. Serial dependence remains within each prefix path. We retain cells with at least {{U_NP}} effective prefixes, {{U_NF}} effective families and at least {{U_FLOOR}}% of the peak grid density. We used bandwidth multipliers of {{U_WIDTHS}} relative to the training-prefix standard deviation on each retained axis. All widths share the same training-derived domain, padded by {{U_PADDING}} standard deviations at each end. All {{U_GRID_N}} grid resolutions use cell centers on that domain. We average squared changes in local intensity over {{Q_FAMILY_TEST}} whole-family deletions and over the originally supported cells, weighting cells by original density, then take the square root. This reports instability in nats on the part of the map being interpreted.

At {{U_GRID}} cells per axis, bandwidth {{U_H}} supported {{U_AREA1}}% of the one-dimensional interval and {{U_MASS1}}% of its in-domain mass. On the planar chart it supported {{U_AREA2}}% of the area and {{U_MASS2}}% of the mass. Corresponding family-deletion RMS changes were {{U_RMS1}} and {{U_RMS2}} nats. Refining the grid from {{U_COARSE}} to {{U_GRID}} cells per axis changed the reference planar area fraction by {{U_GRID_DEL}} percentage points.

| Bandwidth (training SD) | Supported area | Supported in-domain mass | Family-deletion RMS (nats) |
|---:|---:|---:|---:|
{{U_SMOOTH_TABLE}}

: Bandwidth sensitivity on the finer planar grid. {#tbl:family_support}

Smoothing extends the influence of observed visits across more of the domain. A smooth color can coexist with little evidence for extrapolation. The contrasts and coverage measures appear together in [@fig:uncertainty].
