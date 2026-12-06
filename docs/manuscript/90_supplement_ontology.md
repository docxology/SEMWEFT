# Supplementary material {#sec:supplement}

The tables collect definitions and measured outcomes for use alongside the article.

- Ontology and units ([@sec:ontology])
- Sampling, map support and file edits ([@sec:supplement-fields])
- Pretrained model measurements ([@sec:supplement-pretrained])
- Training objectives and paired seeds ([@sec:supplement-training])
- Crossed vocabulary and intervention estimates ([@sec:supp-crossed-labels])
- Fiber doses, peak replication and training confirmation ([@sec:dose-supplement])
- Crossed materials, continuous dose intervals and training budgets ([@sec:crossing-supplement])
- Fresh-context edits and planar sensitivity ([@sec:context-supplement])
- Training transfer across grammar frames ([@sec:training-transfer-supplement])
- Natural chart and fiber interventions ([@sec:component-supplement])
- Planar density modes and their occupied basins ([@sec:planar-supplement])
- Auxiliary field strength and grammar accuracy ([@sec:training-weight-supplement])
- Measured terminal normalization ([@sec:terminal-normalizer-supplement])
- Measurement sites and study index ([@sec:study-ledger-supplement])
- Training stage, raw-state checks and training controls ([@sec:stage-supplement])

## Ontology and units {#sec:ontology}

A hidden state has a token position, a model layer and a sampling unit. The clock can instead index a training update, an edit decision or a code revision. The final column specifies the operation that gives each symbol its meaning. Bandwidths and distances along a fitted axis are in units of that axis's reference standard deviation, the coordinate standard deviation of the sample that fitted it. Studies that fitted their charts on training states report training SD, and studies that fitted them on a separate calibration split report calibration SD.

| Symbol | Object | Domain or units | Operational meaning |
|:---|:---|:---|:---|
{{ONTOLOGY_TABLE_ROWS}}

: Notation, units and measurement sites. Logit differences use natural logarithms (nats). Coordinates belong to the fitted frame named in each experiment. {#tbl:ontology}
