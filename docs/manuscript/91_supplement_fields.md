## Sampling, map support and file edits {#sec:supplement-fields}

Independent draws supply the sampling units for the synthetic field. For the language-model field, several observed prefixes can come from the same prompt family. The file-edit comparison instead follows each fixture through its counterfactual branches.

| Sample size | Both modes recovered | Pointwise Wilson interval | Correct count | Median larger location error (SD) |
|---:|---:|---:|---:|---:|
{{SYN_ROWS}}

: Joint recovery of both population modes across {{SYN_REPS}} independent samples at each size. The rare component has mass {{SYN_W}} and separation {{SYN_SEP}} within-component standard deviations. At bandwidth {{SYN_H}}, recovery requires the correct peak count and both locations within {{SYN_TOL}} standard deviations of their population targets. The Wilson score interval is pointwise for each fixed simulation setting. The median location error uses only samples with the correct peak count and takes the larger of their two location errors. {#tbl:sample_sweep}

| Bandwidth (training SD) | Supported area | Supported in-domain mass | Family-deletion RMS (nats) |
|---:|---:|---:|---:|
{{U_SMOOTH_TABLE}}

: Held-out {{Q_MODEL_BASENAME}} prefix support on a planar grid of {{U_GRID}} cells per axis. Area weights each grid cell equally. In-domain mass weights it by estimated density. The last column gives the density-weighted root-mean-square change in local intensity, in nats, after deleting one whole prompt family at a time. The support rule uses [@eq:family-support]. {#tbl:family_support}

| Branch at decision one | Contracts passed at decision two | Complete fixtures |
|:---|---:|---:|
{{EDIT_ROWS}}
: Executable contract success after the second edit, by the branch taken at the first decision. Each arm starts from the same fixtures and uses the same frozen decoder. A fixture passes only if every withheld test input gives the target result. The denominator counts complete fixtures in that branch. {#tbl:pairedsuccess}
