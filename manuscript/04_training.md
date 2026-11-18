# Teaching a decoder a fixed semantic chart {#sec:training}

Can an explicit training objective place meanings at requested coordinates, and does that placement transfer to new ways of asking the same question? A controlled decoder lets us change the objective while holding its initialization, token stream, update count, and evaluation prompts fixed. The clock here counts optimizer updates. At each saved step we score every probe against the weights produced by that many parameter updates.

## Corpus and paired intervention

The {{TR_C}} target continuations are *shore* and *lender* for **bank**, and *bird* and *hoist* for **crane**. Each sense has {{TR_CUE_N}} cues. A river, stream, flood, or water cue selects the shore sense. Loan, mortgage, credit, or cash selects the lender sense. English prompts ask for an interpretation. Python snippets express the same choice as a dictionary value, a function return, or an assignment inside a conditional. For example, reversing the order of the two keys in the dictionary-record format tests whether the learned cue survives a change in source layout.

The training set crosses {{TR_PAIR_N}} cue–sense pairs with {{TR_FAM_TRAIN}} English and Python families, giving {{TR_TRAIN}} sequences. The test set crosses the same pairs with {{TR_FAM_TEST}} held-out English and Python families, giving {{TR_TEST}}. Family holdout assesses transfer to new constructions over this vocabulary. It gives no independent sample of new words, new domains, or native speakers' judgments. Tokenization separates words, punctuation and line breaks. The readout is the final prefix position immediately before the sense word. Every earlier token is available to that position under causal masking.

The decoder has {{TR_BLOCKS}} pre-normalized Transformer blocks, {{TR_HEADS}} attention heads, width {{TR_WIDTH}} and a {{TR_FF}}-unit GELU feed-forward layer [@vaswani2017]. The model contains {{TR_PARAMS}} parameters including the auxiliary head. After the last normalization, the first two hidden coordinates give the chart $z=(h_1,h_2)$. The coordinate indices remain fixed across updates and seeds. Their learned representations can differ between independently trained models. We put the target distributions for shore, lender, bird and hoist at the corners ${{TR_TARGETS}}$, respectively. Each target $Q_c$ is a bivariate Gaussian with standard deviation {{TR_SD}} on each axis. These locations prescribe an arrangement for the decoder to learn.

Let $P_c$ be the empirical chart distribution for class $c$, $k$ the Gaussian kernel with bandwidth {{TR_KERNEL}} and $C={{TR_C}}$. We use squared maximum mean discrepancy (MMD) to measure agreement with the specified field [@gretton2012]. With independent draws denoted by primed variables, the loss is

$$
\mathcal D = \frac{1}{C}\sum_{c=1}^{C}\left[
\mathbb E_{P_c P_c} k(Z,Z') - 2\mathbb E_{P_c Q_c} k(Z,Y) +
\mathbb E_{Q_c Q_c} k(Y,Y')\right].
$$ {#eq:training_mmd}

The empirical within-class expectation in [@eq:training_mmd] includes diagonal pairs. We evaluate both target expectations by Gaussian integration. This gives a differentiable target with no random target draws. Each step samples {{TR_PER_CLASS}} examples from each class with replacement. The **ordinary** arm minimizes mean next-token cross-entropy over all non-padding targets. The **field** arm adds ${{TR_WEIGHT}}\mathcal D$. The **classifier** arm instead adds {{TR_WEIGHT}} times the cross-entropy of a learned {{TR_C}}-class linear readout of the full {{TR_WIDTH}}-dimensional state at the same position. The **shuffled** arm uses the field loss with a fresh permutation of the {{TR_BATCH}} class assignments each step. Each shuffle retains the class counts while disrupting their relationship to the examples. During evaluation all arms use the original labels. The equal numerical loss weights compare these {{TR_ARMS}} specified recipes. Each auxiliary objective produces its own gradient scale.

The original {{TR_N}} seeds are {{TR_SEEDS}}, with {{TR_ARMS}} arms per seed. All {{TR_RUNS}} runs use {{TR_CPU_THREADS}} CPU thread, {{TR_DTYPE}} arithmetic, no dropout, {{TR_OPT}} with learning rate {{TR_LR}} and weight decay {{TR_WD}}, and a gradient norm cap of {{TR_CAP}}. We save weights and evaluate both splits at updates {{TR_STEPS}}. The {{TR_CKPT}} stored checkpoints reproduce all {{TR_EVAL}} split-level evaluations, including family accuracies and class coordinates. The paired initial weights and batch-order hashes agree for every seed.

## What transferred to held-out constructions

The field arm's mean squared MMD was {{TR_M_TRAIN}} on training families at the endpoint. Its mean held-out discrepancies at successive checkpoints were {{TR_M_CURVE}}. The whole-vocabulary decision at the sense position and the loss over every token rank the arms differently [@tbl:training_outcomes].

| Training objective | Held-out field error | Held-out continuation accuracy | Held-out next-token NLL |
|:-------------------|---------------------:|-------------------------------:|------------------------:|
{{TR_TABLE}}

: Mean outcomes over {{TR_N}} paired seeds at update {{TR_END}}. Field error is class-averaged squared MMD. Next-token negative log likelihood is in nats per non-padding token. {#tbl:training_outcomes}

Against ordinary training the aligned field lowered held-out field error by {{TR_M_ORD}} and raised continuation accuracy by {{TR_ACC_ORDINARY}} percentage points on average. Relative to the shuffled control it lowered field error by {{TR_M_SHUF}}, with {{TR_SHUF_MMD_IMPROVE}} of {{TR_N}} paired seeds improving. The mean accuracy difference against shuffled targets was {{TR_ACC_SHUFFLED}} points, with a paired seed-bootstrap interval of $[{{TR_CI_SHUFFLED}}]$ points. Against the classifier it was {{TR_ACC_CLASSIFIER}} points, with an interval of $[{{TR_CI_CLASSIFIER}}]$. The intervals enumerate the {{TR_RESAMPLES}} possible ordered with-replacement resamples of the {{TR_N}} seed blocks. They describe initialization and minibatch variability conditional on this one corpus. In particular, the shuffled control supplies little evidence for an accuracy benefit unique to class-aligned targets.

At update {{TR_MID}}, the classifier attained {{TR_CL_MID}}% held-out continuation accuracy and the aligned field reached {{TR_F_MID}}%. By update {{TR_END}} the ordering had reversed. The final field arm's mean all-token loss of {{TR_FIELD_END}} exceeded its own step-{{TR_EARLY}} loss of {{TR_FIELD_EARLY}} despite the improvement in sense prediction. On a tiny corpus a decoder can commit increasingly strongly to the training syntax while transferring an intended continuation to an unfamiliar construction. Here the imposed geometry changed in the intended direction and the endpoint accuracy contrast depends materially on the comparator and checkpoint.
