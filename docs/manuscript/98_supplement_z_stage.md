```{=latex}
\Needspace{\dimexpr0.06\textheight+4\baselineskip\relax}
```

## Training stage, raw-state checks and training controls {#sec:stage-supplement}

| Checkpoint | Word | Full sample | Joint omissions | Single omissions | Intended wins | Mean margin |
|:---|:---|:---|---:|---:|---:|---:|
{{ST_PEAK_TABLE}}

: Terminal projected peak rule and displayed choices on the component battery, by checkpoint. Wins and margins use the jointly held-out endings of each word. Margins are intended-minus-alternative logits in nats. {#tbl:stage-peaks}

| Checkpoint | Word | Whole donor | Chart allocation | Fiber allocation | Interaction | Additive failures, same | Additive failures, opposite |
|:---|:---|---:|---:|---:|---:|---:|---:|
{{ST_DONOR_TABLE}}

: Opposite-minus-same donor contrasts at the terminal cut in nats, with order-averaged allocations. Additive failures count strict disagreements between the joint edit and the sum of separately normalized chart-only and fiber-only margins. {#tbl:stage-donors}

| Checkpoint | Hybrid | Median norm ratio | Largest norm ratio | Median cosine to receiver | Median nearest distance | Upper-decile nearest distance | Largest nearest distance |
|:---|:---|---:|---:|---:|---:|---:|---:|
{{ST_SUPPORT_TABLE}}

: Hybrid cue states at the terminal cut. Norm ratio divides the hybrid norm by the receiver norm. Nearest distance is the Euclidean distance to the closest intact cue state of the same word, divided by the median nearest-neighbor distance among intact states. {#tbl:hybrid-support}

| Checkpoint | Word | Refits passing on the full sample | Refits passing every omission | Largest axis rotation (degrees) |
|:---|:---|---:|---:|---:|
{{ST_REFIT_TABLE}}

: Projected peak rule after refitting the terminal anchor axis on calibration subsets, each omitting a calibration format or a calibration clue. Evaluation material is unchanged. Rotation is measured from the axis fitted on all calibration material. {#tbl:chart-refits}

| Checkpoint | Word | Chart | Omitted head weight (%) | Error per token pair (nats) | Sign agreement per token pair (%) | Centered margin per token pair (nats) |
|:---|:---|:---|---:|:---|:---|:---|
{{ST_HEAD_TABLE}}

: Frozen head read through three charts fitted on calibration cue states and evaluated on held cue states. Error and centered margin are root mean squares about the calibration center. The head plane is spanned by the scored head-row differences. {#tbl:head-error}

| Contrast | Mean difference (points) | Exact interval | Seeds positive/zero/negative | Sign reference |
|:---|---:|:---|:---|---:|
{{TC_CONTRAST_TABLE}}

: Endpoint differences in held-out accuracy between matched training arms across {{TC_SEEDS}} seeds, in percentage points of {{TC_EVALUATED}} held cases. The sign reference is the exact two-sided fraction under sign symmetry, unadjusted. {#tbl:training-controls}

| Arm | Mean accuracy (%) | Mean discrepancy from own targets | Mean squared distance from own centers |
|:---|---:|---:|---:|
{{TC_ARM_TABLE}}

: Endpoint means by arm across {{TC_SEEDS}} seeds. The ordinary, shuffled and classifier arms are the archived fits, for which the two geometric columns were not recomputed. {#tbl:control-arms}

| Checkpoint | Nouns passing, full sample | Nouns passing every omission | Intended wins | Order reversals (%) | Fiber effect, earlier cut | Fiber effect, terminal cut |
|:---|---:|---:|---:|---:|---:|---:|
{{SF_TABLE}}

: Crossed answer-vocabulary battery by checkpoint. Wins count intended displayed tokens on the jointly held-out questions. Fiber effects are mean opposite-minus-same changes of the intended margin under equal-length edits, in nats. {#tbl:stage-battery}

| Noun | Wins, post-trained | Wins, base | Wins, smaller base | Terminal fiber effect, post-trained | Terminal fiber effect, base | Terminal fiber effect, smaller base |
|:---|---:|---:|---:|---:|---:|---:|
{{SF_WORD_TABLE}}

: Crossed answer-vocabulary battery by noun. Columns follow the post-trained checkpoint, its base release and the smaller base checkpoint. Fiber effects are in nats. {#tbl:stage-battery-words}

| Checkpoint | Word | Reader | Held-format error | Held-clue error | Jointly held error | Sign agreement per token pair (%) |
|:---|:---|:---|---:|---:|---:|:---|
{{RD_TABLE}}

: Readers of the full frozen-head margin fitted on calibration cue states of the component battery. Errors are root mean squares in nats, averaged over the token pairs of a word. Sign agreement compares each prediction with the full margin on jointly held endings. {#tbl:fitted-readers}

| Contrast | Mean difference (points) | Exact interval | Seeds positive/zero/negative | Sign reference |
|:---|---:|:---|:---|---:|
{{PC_TABLE}}

: Endpoint differences in held-out accuracy between the plane-classifier arm and archived arms across {{TC_SEEDS}} seeds, in percentage points. {#tbl:plane-control}

| Contrast | Mean difference | Range or exact interval | Seeds positive/zero/negative | Sign reference |
|:---|---:|:---|:---|---:|
{{UF_TABLE}}

: Endpoint differences between the field arm without self-pairs and other arms across {{UF_SEEDS}} seeds. Class standard deviations are per chart axis, averaged over classes; their reference is the exact sign test. Accuracy rows compare the rerun registered field arm, ordinary training and the fixed-center arm. {#tbl:unbiased-field}

{{AN_DEPTH_HEADERS}}
{{AN_TABLE}}

: Mean change of the recipient's intended margin in nats when one site's residual is replaced by that of the matched opposite-sense prompt, with the number of reversed winners in brackets. Each cell averages {{AN_PER_ORDER}} prompts. Anchor patches with the clue after the anchor, and anchor patches at the embedding and terminal cuts, are structural controls. {#tbl:anchor-patching}

{{AN_WORD_HEADERS}}
{{AN_ACCURACY_TABLE}}

: Intact choices on the anchor-patching battery by clue order. Margins are intended-minus-alternative logits in nats. {#tbl:anchor-accuracy}

| Checkpoint | Word | Full sample | Joint omissions | Intended wins | Whole donor | Chart allocation | Fiber allocation | Additive failures, same | Additive failures, opposite |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|
{{FM_COMP_TABLE}}

: Component battery on the {{MODEL_SMOL_SHORT}} base checkpoint and its instruction-tuned release. Contrasts and allocations are opposite-minus-same donor effects at the terminal cut in nats. {#tbl:family-components}

| Checkpoint | Nouns passing, full sample | Nouns passing every omission | Intended wins | Order reversals (%) | Fiber effect, earlier cut | Fiber effect, terminal cut |
|:---|---:|---:|---:|---:|---:|---:|
{{FM_BATTERY_TABLE}}

: Crossed answer-vocabulary battery on the {{MODEL_SMOL_SHORT}} base checkpoint and its instruction-tuned release. Fiber effects are in nats. {#tbl:family-battery}

| Panel | Contrast | Update-integrated (points) | Exact interval | Seeds positive/negative | Sign reference | Last update (points) | Exact interval, last update |
|:---|:---|---:|:---|:---|---:|---:|:---|
{{VG_TABLE}}

: Validation-grammar test at the preselected weight, across {{VG_SEEDS}} fresh seeds. The new frames were scored once. {#tbl:validation-grammar}
