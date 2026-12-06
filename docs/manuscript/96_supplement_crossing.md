## Crossed materials, continuous dose intervals and training budgets {#sec:crossing-supplement}

| Decoder | Word | Origins | Full peak | Joint passes | All omissions | Paired gap (SD) |
|:---|:---|:---|:---|:---|:---|---:|
{{CROSS_PEAK_TABLE}}

: Terminal anchor decisions at {{CROSS_WIDTH}} calibration SD. Origin codes give format then clue ({{CROSS_ORIGIN_KEY}}). Joint passes are the passing and evaluated deletions. All omissions additionally requires the undeleted panel and the individual format and clue deletions to pass. The gap is oriented on calibration prefixes. {#tbl:crossing-peaks}

| Decoder | Word | Origins | Margin | Raw wins | Adj. wins | Fiber on | Fiber off |
|:---|:---|:---|---:|:---|:---|---:|---:|
{{CROSS_CUE_TABLE}}

: Final cue and terminal fiber intervention by material cell. Origin codes give format then clue ({{CROSS_ORIGIN_KEY}}). The intended margin uses the displayed token pair. Raw and adjusted wins count correct choices before and after subtracting the calibration token gap. On- and off-display fiber effects compare opposite- and same-sense donors using the displayed and alternative token pairs, respectively. Margins and fiber effects are in nats. {#tbl:crossing-cues}

| Decoder | Word | Outcome (nats) | Format | Clue | Interaction |
|:---|:---|:---|:---|:---|:---|
{{CROSS_EFFECT_TABLE}}

: Finite material-origin contrasts. Entries report the effect and, in parentheses, the minimum and maximum across matched joint omissions. All values are in nats. Main effects average over the other origin. The interaction is the change in the format effect when the clue source changes. {#tbl:crossing-effects}

| Decoder | Word | Matched paths | Positive length | Missed by grid | Mean disagreement (% of dose) |
|:---|:---|---:|---:|---:|---:|
{{WINDOW_TABLE}}

: Terminal intervals of strict donor-arm disagreement on the earlier graduated-dose material. The mean is expressed as a percentage of the unit dose range. It divides total disagreement length by all matched unit paths, including those whose disagreement length is zero. A missed interval has positive length and contains no sampled strict disagreement. {#tbl:decision-windows}

| Reference | Budget gain | Interval | Holm $p$ | Final gain | Same sign | Pooled gain |
|:---|---:|:---|---:|---:|:---|---:|
{{BUD_TABLE}}

: Accuracy gains in percentage points for the field objective relative to each reference. The budget mean accounts for unequal update spacing. Its percentile interval resamples whole training seeds. Final gain uses the last checkpoint. Same sign counts seeds with matching signs for budget and final gains, treating a tie as a separate sign category. Pooled gain combines historical and fresh endpoints with equal seed weights. {#tbl:budget-gains}
