## Pretrained model measurements {#sec:supplement-pretrained}

The anchor map measures geometry at the ambiguous word. A later cue supplies the scores for the two named continuation tokens. The {{MODEL_QWEN_SHORT}} depth study, the paired-decoder study and the crossed lexical panels each use their own held-out prompts and training frames.

| Anchor | Two continuation tokens | Full correct | Chart correct | Held-out $R^2$ | Fiber RMS (nats) |
|:---|:---|---:|---:|---:|---:|
{{DEPTH_ENDPOINT_TABLE}}

: {{MODEL_QWEN_SHORT}} terminal decision cues on held-out prompt families. Full and chart columns count correct pair preferences. The chart uses {{DEPTH_CHART_DIM}} principal directions fitted on training families. The signed score is the logit for the first listed token minus the logit for the second. The fiber RMS gives the typical magnitude of the complementary score in nats. {#tbl:depth-fiber}

| Anchor | Cohort | Peak counts at {{X_MIDWIDTH}} SD | Joint bootstrap at {{X_PRIMARY}} SD | {{MODEL_QWEN_SHORT}} shift (flips) | {{MODEL_SMOL_SHORT}} shift (flips) |
|:---|:---|---:|---:|---:|---:|
{{X_PEAK_TABLE}}

: Terminal anchor peaks and cue interventions in {{MODEL_QWEN_SHORT}} and {{MODEL_SMOL_SHORT}}, in that order. The bootstrap column gives the fraction of paired whole-family resamples passing the joint peak rule. Shift is the mean absolute change in the final pairwise logit difference, in nats, after removing the cue fiber. Parentheses count changed preferences among held-out prompts for that word. {#tbl:matched-terminal}

| Decoder | Fiber | Chart | Norm control | Fiber minus norm control | Delete-one range |
|:---|---:|---:|---:|---:|---:|
{{X_AREAS_TABLE}}

: Mean absolute change in the final token-pair logit difference, averaged over normalized depth with the trapezoidal rule. All estimates are in nats. The last column gives the range of the paired fiber-minus-norm-control mean after omitting each held-out family in turn. {#tbl:transport-area}

| Format / clue | {{MODEL_QWEN_SHORT}} passes | {{MODEL_SMOL_SHORT}} passes | {{MODEL_QWEN_SHORT}} order flips | {{MODEL_SMOL_SHORT}} order flips |
|:---|---:|---:|---:|---:|
{{LEX_TABLE}}

: Terminal peak recovery and answer-order sensitivity by format and clue split. Robust counts give the words that pass the registered peak and deletion rule within each decoder. Flip counts compare two orders of the same alternatives on identical base texts. The fitted-format, fitted-clue cell reuses the calibration prompts. {#tbl:lexical-crossing}

| Decoder | Component | Midpoint (nats) | Terminal (nats) | Delete one family | Delete one clue |
|:---|:---|---:|---:|---:|---:|
{{DONOR_TABLE}}

: Change in final intended-token margin, in nats, for an opposite-sense donor relative to a same-sense donor. Negative values indicate greater suppression by the opposite-sense donor. The last columns give the range of terminal means after deleting one entire format or one clue index. The latter removes that clue wherever it occurs as receiver or donor. {#tbl:pretrained-donors}

The original lexical crossing evaluated {{GA_WORDS}} anchors. For *{{GA_ANCHOR}}* in its joint format and clue holdout, reversing the displayed continuations changed {{GA_Q_FLIPS}} of {{GA_Q_PAIRS}} preferences in {{MODEL_QWEN_SHORT}} and {{GA_S_FLIPS}} of {{GA_S_PAIRS}} in {{MODEL_SMOL_SHORT}}. On these same recipients, the terminal {{GA_TRANSFER}} estimate for opposite-sense minus same-sense donors was {{GA_Q_EFFECT}} and {{GA_S_EFFECT}} nats, respectively. [@tbl:lexical-crossing; @tbl:matched-geometry-donor]

| Anchor | Modes | Natural fiber | Equal-length fiber |
|:---|:---:|---:|---:|
{{MATCH_TABLE}}

: Terminal anchor modes and donor specificity on the same doubly held-out prompts in {{MODEL_QWEN_SHORT}} and {{MODEL_SMOL_SHORT}}, in that order. The last two columns give the mean opposite-minus-same donor change in the recipient’s intended-token margin, in nats. The mode count uses the ambiguous anchor token. The transfer acts on the later answer cue. {#tbl:matched-geometry-donor}

| Checkpoint | Anchor | Gap [{{NEW_CI}}% interval] | Cuts | Order flips | Correct |
|:---|:---|:---|:---:|---:|---:|
{{NEW_TABLE}}

: Doubly held-out results for the new continuation pairs. The terminal mean paired gap and its crossed format-by-clue bootstrap interval use calibration standard deviations. Cuts give the uninterrupted run of sense-associated two-mode detections ending at the final block, before deletion tests. Flips count base prompts whose preferred continuation changed after exchanging the options. Correct counts each option ordering separately. {#tbl:fresh-targets}

| Decoder | Word | Width (SD) | Prior full | Prior joint | Fresh full | Fresh single | Fresh joint |
|:---|:---|---:|:---:|---:|:---:|---:|---:|
{{SB_PEAK_TABLE}}

: Terminal peak results for the repeated words. “Full” applies the two-sense mode rule to the intact held-out panel. “Single” gives passing format and clue omissions over all single omissions. “Joint” gives passing format–clue omissions over all joint omissions. Each width uses that study's calibration scale. Fresh families and clues have different identities from their predecessors. {#tbl:seal-bat-peaks}

{{SB_CUT_HEADER}}
{{SB_DONOR_TABLE}}

: Equal-length fiber transfer. At each native cut the entry is the mean final intended-minus-alternative margin under opposite-sense transfer minus that under same-sense transfer, in nats. The last column counts terminal opposite-sense transfers that change the intact preference, one observation per recipient and alternative donor clue. {#tbl:seal-bat-fiber}
