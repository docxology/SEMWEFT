## Auxiliary field strength and grammar accuracy {#sec:training-weight-supplement}

Each coefficient conditions a separate fit. The ordinary trajectory is shared within seed. We repeated the entire training and scoring schedule in an independent workspace and verified every saved state by digest. Reopening {{WT_CHECKS}} checkpoints and comparing padded and exact-length batches reproduced {{WT_ITEMS}} full-vocabulary winners, with maximum absolute target-margin difference {{WT_WORST}} nats.

| Held frames | Coefficient | True gain | Shuffled gain | True minus shuffled | Seed interval | Final specificity |
|:---|---:|---:|---:|---:|:---|---:|
{{WT_CURVE_TABLE}}

: Full-vocabulary accuracy contrasts in percentage points. Gain subtracts ordinary training at matched initialization and update. Specificity subtracts the shuffled-label decoder at the same coefficient. Integration weights each optimizer interval by duration. Final specificity uses the last saved state. {#tbl:training-weights}

| Held frames | Coefficient change | Mean change | Seed interval | Sign $p$ | Holm $p$ | Final change |
|:---|:---|---:|:---|---:|:---|---:|
{{WT_SHIFT_TABLE}}

: Paired changes in label-specific accuracy in percentage points from [@eq:weight-increment]. The exact sign reference assigns a common sign to the complete trajectory of each seed and requires sign symmetry. The registered family contains the adjacent changes on the new frames. Legacy rows provide descriptive references. {#tbl:weight-adjacency}
