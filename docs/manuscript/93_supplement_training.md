## Training objectives and paired seeds {#sec:supplement-training}

Each seed identifies the decoders that began with matching weights and minibatch schedules. Accuracy differences pair the objectives within that seed. All {{SER_COHORTS}} cohorts share the evaluation corpus.

| Training objective | Held-out field discrepancy | Held-out continuation accuracy | Held-out next-token NLL |
|:-------------------|---------------------:|-------------------------------:|------------------------:|
{{TR_TABLE}}

: Mean held-out outcomes over {{TR_N}} paired training seeds at update {{TR_END}}. Field discrepancy is the class-averaged squared maximum mean discrepancy. Continuation accuracy scores the intended token at the decision site. Next-token negative log likelihood averages nats over every non-padding token. {#tbl:training_outcomes}

| Accuracy contrast at the endpoint | Original mean (pp) | Replication mean (pp) | Replication paired interval (pp) | Pooled mean (pp) |
|:---|---:|---:|:---:|---:|
{{SEED_ACCURACY_TABLE}}

: Field-minus-reference difference in held-out continuation accuracy at the endpoint, in percentage points. Each seed supplies a difference against its paired reference arm. Intervals resample complete replication seeds. The pooled column weights all {{SEED_POOLED_N}} seeds equally. The replication cohort supplies the primary replication tests. {#tbl:seed-replication}

| Residual-stream cut | Held-out field discrepancy | Fiber RMS (nats) | Pair preferences reversed by dropping the fiber (%) |
|:---|---:|---:|---:|
{{SEED_TRACE_TABLE}}

: Mean geometry and readout measurements over {{SEED_FRESH_N}} field models of the replication cohort at the final update. Each model contributes {{SEED_TRACE_TEST}} held-out decisions at each residual cut. Removing the fiber retains the training intercept and the native chart term. {#tbl:seed-depth}

| Cut | Change (nats) [{{CSEED_CI}}% CI] | Holm $p$ | Fiber flips (%) | Chart flips (%) |
|:---|:---|---:|---:|---:|
{{CSEED_ROWS}}

: Final predictions of field-trained models after {{CSEED_STEPS}} training updates. Change gives the target-margin difference between opposite- and same-sense fiber donors. Brackets give the percentile confidence interval across paired seeds. The last columns count preference reversals relative to the intact recipient under an opposite-sense fiber or chart transfer. {#tbl:causal-seed-donors}

| Cohort | Seeds | Field minus ordinary (pp) | Field minus shuffled (pp) |
|:---|---:|---:|---:|
{{SER_TABLE}}

: Paired full-vocabulary accuracy differences for field training, in percentage points, at the final saved update. Each interval resamples whole seeds within the named cohort. All {{SER_COHORTS}} cohorts use the same objectives, architecture and evaluation corpus. {#tbl:four-cohorts}
