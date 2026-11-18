## Replicating the training intervention across seeds {#sec:seed-replication}

The original {{SEED_ORIGINAL_N}} initializations suggested that field training could improve continuation accuracy against ordinary training. We froze {{SEED_FRESH_N}} additional seed IDs and the {{SEED_PRIMARY_N}} primary comparisons before training. Each new seed generated a matched set of {{SEED_ARMS}} interventions on the same corpus with identical starting tensors and minibatch sequences. We held the architecture, vocabulary, data splits, target field, loss weights, optimizer, stopping rule and checkpoint schedule fixed. The {{SEED_FRESH_FITS}} fresh fits yielded {{SEED_CHECKPOINTS}} checkpoints. Reloading them reproduced all {{SEED_SPLIT_CHECKS}} stored train and held-out evaluations exactly.

::: {.definition #def:replication-unit title="Paired seed replication"}
A replication unit is one initialization together with its minibatch schedule and all assigned training objectives. Its outcome is the difference in a prespecified held-out score between two objectives at the same optimizer step.
:::

Let $G$ denote a seed cohort, $C$ the fixed evaluation corpus and $A_{s,a}(C,k)$ the continuation accuracy for seed $s$ under objective $a$ at optimizer step $k$. We estimate the average paired contrast and its difference between cohorts as

$$
\widehat\Delta_G(a,b;k)=\frac{1}{\lvert G\rvert}\sum_{s\in G}\big[A_{s,a}(C,k)-A_{s,b}(C,k)\big],\qquad
D_{F,O}=\widehat\Delta_F-\widehat\Delta_O .
$$ {#eq:seed-replication}

Here $F$ and $O$ denote the fresh and original seed sets. In [@eq:seed-replication], conditioning on $C$ gives each seed one vote regardless of how many tokens, prompts or checkpoints were scored. At the fixed endpoint of {{SEED_ENDPOINT}} updates we compared field training with ordinary training and with shuffled targets. We evaluated each primary contrast against all within-seed sign assignments and applied Holm's step-down adjustment across the primary tests at familywise level {{SEED_PRIMARY_ALPHA}} [@holm1979]. The sign reference assumes joint invariance to independent sign changes under its null [@winkler2014]. The deterministic seed list and fixed corpus delimit that inference. The {{SEED_CI_LEVEL}}% percentile intervals use {{SEED_BOOT_DRAWS}} resamples of whole seed blocks.

| Accuracy contrast at the endpoint | Original mean (pp) | Fresh mean (pp) | Fresh paired interval (pp) | Pooled mean (pp) |
|:---|---:|---:|:---:|---:|
| Field minus ordinary | {{SEED_ORIGINAL_ORDINARY_PP}} | {{SEED_FRESH_ORDINARY_PP}} | [{{SEED_FRESH_ORDINARY_CI_LO}}, {{SEED_FRESH_ORDINARY_CI_HI}}] | {{SEED_POOLED_ORDINARY_PP}} |
| Field minus shuffled | {{SEED_ORIGINAL_SHUFFLED_PP}} | {{SEED_FRESH_SHUFFLED_PP}} | [{{SEED_FRESH_SHUFFLED_CI_LO}}, {{SEED_FRESH_SHUFFLED_CI_HI}}] | {{SEED_POOLED_SHUFFLED_PP}} |

: Seed-block mean percentage-point differences. The pooled column describes all {{SEED_POOLED_N}} seeds. The fresh cohort supplies the primary replication tests. {#tbl:seed-replication}

The fresh observations attenuated the apparent accuracy gain over ordinary training. For the field-minus-ordinary comparison {{SEED_FRESH_ORDINARY_POS}} seeds improved, {{SEED_FRESH_ORDINARY_ZERO}} tied and {{SEED_FRESH_ORDINARY_NEG}} worsened. The two primary sign references counted {{SEED_FRESH_ORDINARY_SIGN_NUM}}/{{SEED_FRESH_ORDINARY_SIGN_DEN}} and {{SEED_FRESH_SHUFFLED_SIGN_NUM}}/{{SEED_FRESH_SHUFFLED_SIGN_DEN}} assignments at least as extreme as observed. The adjusted probabilities were {{SEED_FRESH_ORDINARY_HOLM}} and {{SEED_FRESH_SHUFFLED_HOLM}}. The field discrepancy was more consistent. Field training reduced held-out squared MMD relative to ordinary and shuffled training in {{SEED_FRESH_ORDINARY_MMD_NEG}} and {{SEED_FRESH_SHUFFLED_MMD_NEG}} fresh seeds respectively, with mean differences {{SEED_FRESH_ORDINARY_MMD}} and {{SEED_FRESH_SHUFFLED_MMD}}. These secondary outcomes measure the geometric objective explicitly imposed during training. The original and replication estimates appear in [@tbl:seed-replication] and [@fig:seed-replication].

### Where the trained chart meets the readout

Each of the {{SEED_CHECKPOINTS}} newly trained checkpoints supplies {{SEED_DEPTH_LEVELS}} residual-stream cuts at the decision position, giving {{SEED_DEPTH_SLICES}} checkpoint-depth observations. We followed the embedding, the output of the first block and the output of the final block. At each cut we applied that checkpoint's final normalization and vocabulary head. On intermediate states this is a diagnostic lens. At the last cut it is the decoder's actual computation, and its held-out mean margin and field discrepancy were checked against the independent checkpoint reload. The comparison uses the signed margin of the annotated continuation over the alternative sense of the same noun, such as *shore* versus *lender*.

At each checkpoint and depth we centered states on its {{SEED_TRACE_TRAIN}} training decision positions and split the logit margin into an intercept, the contribution of the first {{SEED_CHART_WIDTH}} coordinate channels and the contribution of the complementary channels. Field training explicitly constrains those fixed coordinate indices at the final block. The realized features and decoder weights still evolve with training. We measured each model in its own frame and averaged scalar summaries over matched seeds. Comparing coordinate vectors directly between independently initialized models would require a separate alignment assumption.

| Residual-stream cut | Held-out field discrepancy | Fiber RMS (nats) | Pair preferences reversed by dropping the fiber (%) |
|:---|---:|---:|---:|
| Embedding | {{SEED_TRACE_EMBED_MMD}} | {{SEED_TRACE_EMBED_RMS}} | {{SEED_TRACE_EMBED_REVERSE}} |
| First block | {{SEED_TRACE_FIRST_MMD}} | {{SEED_TRACE_FIRST_RMS}} | {{SEED_TRACE_FIRST_REVERSE}} |
| Final block | {{SEED_TRACE_FINAL_MMD}} | {{SEED_TRACE_FINAL_RMS}} | {{SEED_TRACE_FINAL_REVERSE}} |

: Endpoint means over {{SEED_FRESH_N}} new field-trained models, each evaluated on {{SEED_TRACE_TEST}} held-out decisions. Removing the fiber retains the training intercept and the native chart term. {#tbl:seed-depth}

The final block achieves the smallest discrepancy to the class-specific field targets, yet the complementary coordinates reverse the chart-only pair preference in {{SEED_TRACE_FINAL_REVERSE}}% of its decisions. Thus successfully shaping the projected class field leaves substantial output-relevant information in its fiber. The binary contrast uses a matched alternative for each noun. The earlier replication accuracy compares the correct continuation against the entire vocabulary.
