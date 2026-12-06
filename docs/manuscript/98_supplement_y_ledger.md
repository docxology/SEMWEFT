```{=latex}
\Needspace{\dimexpr0.06\textheight+4\baselineskip\relax}
```

## Measurement sites and study index {#sec:study-ledger-supplement}

| Quantity | Input to the measurement | Question answered |
|:---|:---|:---|
| Anchor density | Normalized lexical state in a calibration-fitted lexical chart | Where do the selected uses concentrate? |
| Frozen intermediate lens | Final normalizer and original head applied to an intermediate residual | Which logit difference would this fixed early readout give? |
| Additive score residual | Actual normalized cue state and the fixed affine head | How many nats of this intact margin lie in the complement of this chart? |
| Propagated donor effect | Raw cue residual edited in its own chart, other recipient rows retained, then the suffix, normalizer and head | How does this specified intervention change the final margin? |
| Order-averaged allocation and mixed difference | Four within-donor corner margins on the same recipient | How do the averaged marginal effects allocate the measured total, and how far do the corner effects depart from additivity? |

: Measurement sites. The linear algebra of the normalized head and the nonlinear intervention results take different inputs and answer different questions. A quantity in one row is not an estimate of a quantity in another. {#tbl:measurement-sites}

| Study | Local record | Recorded (UTC) | Fixed relative to outcomes |
|:---|:---|:---|:---|
{{LG_STUDY_TABLE}}

: Chronology of the {{LG_STUDY_REGISTERED}} registered studies and {{LG_STUDY_RETROSPECTIVE}} retrospective analyses. Times are written by the local runner into the named record under `evidence/` and are not independently attested. Holm adjustments apply within a study and do not cover the sequence of decisions to add studies, words, endpoints or bandwidths. {#tbl:study-index}

| Step | Projected rule | Planar rule |
|:---|:---|:---|
| Density | Gaussian kernel on the first calibration coordinate, in calibration SD, evaluated on a fixed grid | Equal-weight isotropic Gaussian kernel on unique held prefixes in the calibration-whitened plane |
| Candidate maxima | Interior grid points where the slope changes from positive to negative. A flat top is assigned its midpoint and an endpoint never counts | Mean-shift ascent from every held observation and from a {{DET_GRID}}-by-{{DET_GRID}} grid, stopped at a step below {{DET_STEP_TOL}} bandwidths or after {{DET_MAX_STEPS}} steps |
| Qualification | Height above the higher of the adjacent minima at least the stated fraction of the peak density, with an inclusive comparison | Both eigenvalues of the log-density Hessian below −{{DET_CURVATURE_TOL}} in bandwidth-scaled units. Candidates closer than {{DET_MERGE_TOL}} bandwidths are merged |
| Sense association | Exactly as many qualifying maxima as senses, sorted maxima within the stated distance of the sorted held sense medians, and medians at least the stated distance apart | Exactly as many strict maxima as senses, every observation assigned, and a majority of all prefixes of each sense in a different basin |
| Undefined case | A constant calibration coordinate has no scale and the cell is undefined | A start that fails to converge or to reach a strict maximum is counted as unresolved |

: Specification of the peak detectors. Distances are in calibration standard deviations. Across the {{PM_TOTAL}} terminal fields at {{PM_PRIMARY}} SD the planar search used {{DET_STARTS}} starts, of which {{DET_UNRESOLVED}} were unresolved and {{DET_UNCONVERGED}} unconverged. A majority is taken over all prefixes carrying a sense label, and the basin counts in the planar table give both its numerator and denominator. {#tbl:detector-spec}
