## Replication on new anchors and continuation tokens {#sec:fresh-targets}

A separately registered panel extends the crossed design to {{NEW_OPTIONS}}. Its {{NEW_FORMATS}} new prompt formats and {{NEW_CLAUSES}} new situation clauses yield {{NEW_PROMPTS}} texts per checkpoint, including both option orders. Each continuation occupies one token when appended to every prompt in both tokenizers. Calibration examples alone determine each word's layer-specific PC1, its scale and its orientation. Two independent local runs per checkpoint reproduced identical raw residuals and final token logits. The atlas reports all {{NEW_CELL_N}} combinations of word, checkpoint, format/clue condition, native cut and bandwidth.

On formats and clues held out together, {{NEW_ROBUST}} of {{NEW_WORDS}} new words retained two terminal sense-associated modes in both checkpoints at bandwidth {{NEW_WIDTH}}, including each individual family and clue deletion. For each word in each checkpoint, {{NEW_ALIGNED}} of {{NEW_SENSE_N}} matched clue–format pairs moved in the calibration-defined sense direction. The first cut of continuous two-mode detection depended on the anchor and checkpoint [@fig:fresh-targets].

| Checkpoint | Anchor | Gap [95% interval] | Cuts | Order flips | Correct |
|:---|:---|:---|:---:|---:|---:|
{{NEW_TABLE}}

: Doubly held-out results for the new targets. The terminal mean paired gap and its crossed format-by-clue bootstrap interval use calibration standard deviations. Cuts give the uninterrupted run of sense-associated two-mode detections ending at the final block, before deletion tests. Flips count base prompts whose preferred continuation changed when the options exchanged places. Accuracy counts each option ordering separately. {#tbl:fresh-targets}

Qwen changed its preference in {{NEW_QFLIPS}} of {{NEW_ORDER_N}} option-order pairs and SmolLM2 in {{NEW_SFLIPS}} of {{NEW_ORDER_N}}. SmolLM2 preferred *wildlife* to *document* on {{NEW_SEAL_WILDLIFE}} of {{NEW_SEAL_N}} held-out *seal* texts. The two intended senses occurred equally often, so this prediction was correct on {{NEW_SEAL_CORRECT}} of {{NEW_SEAL_N}}, even though the anchor map separated them. These results extend the geometry and answer-order measurements to two additional words. The hidden-state interchange estimates in [@sec:geometry-specificity] apply to the original donor panel.
