# A single token in two semantic neighborhoods {#sec:context}

A teller counts currency at the bank. A willow bends over the bank. At the end of either phrase, the tokenizer supplies the same integer, 6073, for the five-character string consisting of a space followed by *bank*. The causal transformer has already read different prefixes. Its final state at that token can therefore carry information about financial institutions or river margins. Studies of contextual representations have measured this dependence across layers and models [@ethayarajh2019]. Our experiment asks two narrower questions. Can a two-coordinate chart recover the sense assigned to an occurrence? How much of a named prediction survives that projection?

## Two measurement positions

We ran the `Qwen/Qwen3-0.6B` causal language model locally, with its tokenizer and weights fixed to revision `c1899de` [@qwen2025]. Training and sampling were disabled. Each UTF-8 passage was tokenized without a chat template or inserted special tokens. A causal forward pass supplied the post-normalization hidden vector at every prefix, with 1,024 coordinates after the model's 28 transformer blocks. We recorded input token IDs and character spans, then verified that the anchored occurrence corresponded to exactly one token. The input embedding row of token 6073 is constant across passages. The recorded hidden states change through attention to preceding positions.

The corpus contains 32 authored contexts grouped into eight families. Each family supplies two paired examples per sense. Four prose families supplied the 16 training passages. The 16 held-out passages comprise eight examples from two further prose families and eight from two Python families. The Python pairs use the same function or comment structure with different domain terms. For example, one docstring asks for reconciliation of customer deposits and its twin asks for measurement of sediment deposits. Whole-family holdout limits the reuse of a frame with a different noun. The controlled pairing also narrows the scope of any generalization to these deliberately separable senses.

Each passage ends in the same decision cue asking for the topic. We specified the alternative single-token continuations *finance* and *geography*, including their leading spaces, before measuring the output. For each actual prompt, appending either string had to extend the prefix by exactly its declared token ID. The probe of a sense uses the state at *bank*. The next-token decision uses the state at the end of the appended cue, where the model has had access to the complete passage. We fit one PCA basis to training *bank* states and a second to training cue states. Each basis serves its own measurement position. The prefix landscape uses the fixed *bank* chart for every prefix, including held-out prefixes away from the word of interest.

## What the discarded coordinates contribute

Let $w$ be the difference between the two unembedding rows, $b$ their bias difference, $m$ the training-cue mean and $P_d$ the orthogonal projector onto the first $d$ training-cue principal components. The model's final normalization has already been applied to $h$. Because the vocabulary normalizer cancels in a probability ratio, the conditional comparison can be decomposed exactly.

::: {.proposition #prop:qwenreadout title="Signed decoder contribution of a fiber"}
For a linear vocabulary head, the log-odds of the two fixed tokens split into an intercept, a chart contribution, and a signed residual.
:::

$$
L(h)=\log\frac{p(\mathrm{finance}\mid h)}{p(\mathrm{geography}\mid h)}
= b+w^\top m+w^\top P_d(h-m)+w^\top(I-P_d)(h-m).
$$ {#eq:qwenreadout}

To obtain [@eq:qwenreadout], subtract the two logits and insert $P_d+(I-P_d)=I$. The final term is the part of this particular decision that distinguishing states within the fiber can recover. Its sign can oppose the chart term. A large residual norm alone says little about a decision if $w$ is nearly orthogonal to that residual. Conversely, replacing $w$ with another token pair changes the measured intensity even with identical hidden states and chart coordinates. Relating a linear direction to a causal intervention on a concept requires additional assumptions [@park2024].

The 2D nearest-training-centroid rule identified all 16 held-out *bank* senses. The model preferred the designated topic token on nine of 16 held-out terminal cues, including five of eight prose and four of eight code cases. The two candidates together received a mean of 0.0010 of the probability mass over the full vocabulary. These outcomes answer different operational questions. The first measures recoverability by a trained chart reader. The second measures a constrained comparison in a vocabulary where other continuations collectively receive almost all the mass.

The code-docstring pair makes the distinction visible. Both anchored senses were classified correctly. At the terminal cue the full finance-minus-geography log-odds were $+6.62$ nats for customer deposits and $+4.19$ for sediment deposits. For sediment deposits, the 2D chart contributed $-1.57$ nats, the residual contributed $+2.54$, and the training-mean intercept contributed $+3.22$. A meaningful shift toward geography therefore coexisted with a continuing preference for the finance token.

We predicted full log-odds on held-out cues by retaining only the training intercept and chart contribution. The held-out coefficient $1-\mathrm{SSE}/\mathrm{SST}$ was 0.821 at one dimension and 0.773 at two. PCA orders directions by training-state variance. Out-of-sample prediction of a particular readout can worsen when an additional component changes the displayed contribution. At two dimensions the absolute residual contribution averaged 0.837 nats. Restoring its sign reproduced the actual full-vocabulary-head contrast to within $1.5\times10^{-6}$ nats over all 32 passages and both chart dimensions. The numerator and denominator tokens, measurement position, split, and retained dimension are necessary parts of this result.


A distance-ranked check gives the scale of a near-collision. Among the 120 unordered held-out cue pairs, the median displayed distance was 15.22. The closest pair differed by only 0.07 nats in full log-odds. The second-closest pair, the prose ATM-repair prompt and a cash-reserve Python docstring, lay 1.97 display units apart but differed by 1.49 nats. Their signed fiber contributions differed by 1.69 nats in magnitude, partly offset by the displayed component. Proximity can coincide with predictive agreement or obscure a substantial change in the same named contrast.

Across the 16 held-out passages there were 412 adjacent prefix transitions. At the zero of the first training bank-state coordinate, 28 crossed from negative to nonnegative and 34 crossed back. Their net count was $-6$. Reversing the order within every passage exchanged those counts. Each passage starts a fresh path, so a boundary between prompts contributes zero transitions. The arrows in [@fig:semantic] show the corresponding two-dimensional kernel current; white space in the conditional intensity map indicates insufficient support.
