# Teaching a decoder a fixed semantic chart {#sec:training}

Can an explicit training objective place meanings at requested coordinates, and does that placement transfer to new ways of asking the same question? A controlled decoder lets us change the objective while holding its initialization, token stream, update count, and evaluation prompts fixed. The clock here counts optimizer updates. At step 512, for example, we score every probe against the model after its 512th parameter update.

## Corpus and paired intervention

The four target continuations are *shore* and *lender* for **bank**, and *bird* and *hoist* for **crane**. Each sense has four cues. A river, stream, flood, or water cue selects the shore sense. Loan, mortgage, credit, or cash selects the lender sense. English prompts ask for an interpretation. Python snippets express the same choice as a dictionary value, a function return, or an assignment inside a conditional. For example, reversing the order of the two keys in the dictionary-record format tests whether the learned cue survives a change in source layout.

The training set crosses 16 cue–sense pairs with six families (three English and three Python), giving 96 sequences. The test set crosses the same pairs with four held-out families (two per genre), giving 64. Family holdout assesses transfer to new constructions over this vocabulary. It gives no independent sample of new words, new domains, or native speakers' judgments. Tokenization separates words, punctuation and line breaks. The readout is the final prefix position immediately before the sense word. Every earlier token is available to that position under causal masking.

The decoder has two pre-normalized Transformer blocks, four attention heads, width 128 and a 256-unit GELU feed-forward layer [@vaswani2017]. The model contains 281,656 parameters including the auxiliary head. After the last normalization, the first two hidden coordinates give the chart $z=(h_1,h_2)$. These axes are fixed across updates and seeds. We put the target distributions for shore, lender, bird and hoist at the corners $(-1.5,-1.5),(-1.5,1.5),(1.5,-1.5),(1.5,1.5)$, respectively. Each target $Q_c$ is a bivariate Gaussian with standard deviation 0.35 on each axis. These locations prescribe an arrangement for the decoder to learn.

Let $P_c$ be the empirical chart distribution for class $c$, $k$ the unit-bandwidth Gaussian kernel and $C=4$. We use squared maximum mean discrepancy (MMD) to measure agreement with the specified field [@gretton2012]. With independent draws denoted by primed variables, the loss is

$$
\mathcal D = \frac{1}{C}\sum_{c=1}^{C}\left[
\mathbb E_{P_c P_c} k(Z,Z') - 2\mathbb E_{P_c Q_c} k(Z,Y) +
\mathbb E_{Q_c Q_c} k(Y,Y')\right].
$$ {#eq:training_mmd}

The empirical within-class expectation in [@eq:training_mmd] includes diagonal pairs. We evaluate both target expectations by Gaussian integration. This gives a differentiable target with no random target draws. Each step samples four examples from each class with replacement. The **ordinary** arm minimizes mean next-token cross-entropy over all non-padding targets. The **field** arm adds $0.5\mathcal D$. The **classifier** arm instead adds 0.5 times the cross-entropy of a learned four-class linear readout of the full 128-dimensional state at the same position. The **shuffled** arm uses the field loss with a fresh permutation of the 16 class assignments each step. Each shuffle retains the four class counts while disrupting their relationship to the examples. During evaluation all arms use the original labels. The equal numerical loss weights compare these four specified recipes. Each auxiliary objective produces its own gradient scale.

The five seeds are 11, 23, 37, 53 and 71, with four arms per seed. All 20 runs use CPU float32, no dropout, AdamW with learning rate 0.0008 and weight decay 0.01, and a gradient norm cap of 1. We save weights and evaluate both splits at updates 0, 32, 128, 512 and 1,024. The 100 stored checkpoints reproduce all 200 split-level evaluations, including family accuracies and class coordinates. The paired initial weights and batch-order hashes agree for every seed.

## What transferred to held-out constructions

Terminal training continuation accuracy reached 100% in all arms. The requested arrangement transferred only partly. The field arm's mean squared MMD was 0.0200 on training families and 0.4644 on held-out families. Its held-out error improved from 1.1563 at initialization to 0.8162, 0.7216, 0.4868 and 0.4644 across the four later checkpoints. The whole-vocabulary decision at the sense position and the loss over every token rank the training arms differently [@tbl:training_outcomes].

| Training objective | Held-out field error | Held-out continuation accuracy | Held-out next-token NLL |
|:-------------------|---------------------:|-------------------------------:|------------------------:|
| Ordinary next-token | 1.1250 | 65.6% | 2.4380 |
| Classifier auxiliary | 1.1114 | 73.4% | 2.3936 |
| Shuffled field | 0.7803 | 79.4% | 2.3815 |
| Class-aligned field | 0.4644 | 81.9% | 2.4549 |

: Mean outcomes over five paired seeds at update 1,024. Field error is class-averaged squared MMD. Next-token negative log likelihood is in nats per non-padding token. {#tbl:training_outcomes}

Against ordinary training the aligned field lowered held-out field error by 0.661 and raised continuation accuracy by 16.25 percentage points on average. Relative to the shuffled control it lowered field error by 0.316, with four of five paired seeds improving. The mean accuracy difference against shuffled targets was 2.50 points, with a paired seed-bootstrap interval of $[-11.88,12.19]$ points. Against the classifier it was 8.44 points, with an interval of $[-7.81,26.56]$. The intervals enumerate the $5^5$ possible with-replacement resamples of the five seed blocks. They describe initialization and minibatch variability conditional on this one corpus. In particular, the shuffled control supplies little evidence for an accuracy benefit unique to class-aligned targets.

At update 128, the classifier attained 73.8% held-out continuation accuracy and the aligned field reached 64.4%. By update 1,024 the ordering had reversed. The final field arm's mean all-token loss of 2.455 exceeded its own step-32 loss of 1.814 despite the improvement in sense prediction. On a tiny corpus a decoder can commit increasingly strongly to the training syntax while transferring an intended continuation to an unfamiliar construction. Here the imposed geometry changed in the intended direction and the endpoint accuracy contrast depends materially on the comparator and checkpoint.
