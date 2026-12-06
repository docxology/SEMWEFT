# Following a semantic decision through depth {#sec:depth-study}

The terminal analysis of *{{Q_ANCHOR}}* fixes a layer and asks what a chart preserves. Here we fix a prompt and follow the representation through the decoder. Each of {{DEPTH_FAMILIES}} authored prompt families contains every contrast, both senses and {{DEPTH_VARIANTS}} wording variants. The {{DEPTH_TRAIN_FAMILIES}} training families determine the display coordinates. The other {{DEPTH_TEST_FAMILIES}} families supply the evaluation prompts. A family includes all its paired senses, variants and token contrasts when it is held out or deleted. The observation units in the new experiment are therefore prompts within matched families, with repeated measurements along depth.

## Observations and common coordinates

::: {.definition #def:depth-trace title="Token-by-depth trajectory"}
For a fixed input tokenization, a trace assigns a residual state to each pair of prefix position and completed decoder block. A token path fixes the block and varies the position. A depth path fixes the position and varies the block.
:::

Write $h_{itk}$ for the residual state of prompt $i$ at token $t$ after $k$ completed blocks. At $k=0$ it is the embedding. For a token pair $(a,b)$, apply the frozen model's final normalization $\operatorname{norm}$ and its original vocabulary weights to each recorded state. The resulting depth score is

$$
x_{itk}=\operatorname{norm}(h_{itk}),\qquad s_{itk}^{ab}=(w_a-w_b)^\top x_{itk}+\beta_a-\beta_b .
$$ {#eq:depth-lens}

At the last block [@eq:depth-lens] is the deployed logit difference, checked separately against the complete vocabulary head. At earlier blocks it is a diagnostic readout applied before the network's remaining computation. Vocabulary-space analyses also follow how feed-forward updates promote candidate predictions [@geva2022]. Belrose and colleagues showed that a translator fitted for each layer can improve intermediate predictions [@belrose2023]. Our frozen readout asks how the *same* decision direction behaves along the path. Patchscopes uses a different operation, transplanting a representation into a new computation to inspect what it encodes [@ghandeharioun2024]. Our early-layer scores measure a projection and do not perform a transplant.

We examine the state at the ambiguous anchor word and the state at the terminal decision cue separately. Lens scores always use the corresponding normalized state. A layer-specific, training-only PCA reveals the local organization of the prompt cloud. Its axes can rotate from one layer to another. For measuring actual motion we additionally use one terminal training frame $P_*$ per anchor or cue and contrast. For a given path the fraction of squared step length visible in that fixed display is

$$
M(P_*)=\frac{\sum_{k=1}^{K}\lVert P_*(x_{itk}-x_{it,k-1})\rVert^2}
{\sum_{k=1}^{K}\lVert x_{itk}-x_{it,k-1}\rVert^2}.
$$ {#eq:depth-motion}

In [@eq:depth-motion], $P_*$ denotes the orthogonal projector and $K$ the number of decoder blocks, and paths with zero total displacement have no defined fraction. Distances between coordinates in successive independently fitted charts would include frame motion in the numerator. The fixed frame removes that ambiguity. The token and depth views in the atlas implement the two slices in [@def:depth-trace].

## A decision criterion for the fiber

::: {.definition #def:chart-margin title="Chart margin and signed fiber"}
Let $A$ denote the training intercept plus the contribution retained by the chart, and let $F$ be the signed contribution of the complementary coordinates. The chart margin for the named pair is $\lvert A\rvert$ in nats.
:::

::: {.proposition #prop:strict-reversal title="Strict preference reversal"}
For a pair with nonzero chart and full margins, adding the fiber reverses the preferred token exactly when the fiber opposes the chart and exceeds its margin in magnitude.
:::

For such a pair, multiplication of the signed scores gives

$$
A(A+F)<0\quad\Longleftrightarrow\quad
\operatorname{sgn}(F)=-\operatorname{sgn}(A)\ \text{ and }\ \lvert F\rvert>\lvert A\rvert.
$$ {#eq:reversal}

Indeed, divide the left inequality by $A^2$ to obtain $F/A<-1$. This also proves the sufficient stability condition $\lvert F\rvert<\lvert A\rvert$. A large reinforcing fiber can change the log-odds substantially without changing the preferred token. Exact ties are counted separately. The implemented binary rule selects the first token for a nonnegative score, matching the ordered menu's argmax. Exhaustively summing the corrected and overturned predictions gives a second check on [@prop:strict-reversal].

::: {.corollary #prop:accuracy-balance title="Accuracy balance"}
On any fixed labeled roster, and as a consequence of [@prop:strict-reversal], the change in the number of correct binary preferences is the number of initially wrong decisions corrected by the fiber minus the number of initially correct decisions it overturns.
:::

At the deployed endpoint {{JOINT_BELOW}}/{{JOINT_N}} chart margins exceeded the absolute measured fiber. There were {{JOINT_TIES}} ties. The count of strict crossings was {{JOINT_CROSS}} under [@eq:reversal]. The change in held-out accuracy can be computed from the correction balance in [@prop:accuracy-balance]. This is a diagnostic computed after observing the full state. It does not provide an error certificate for an unobserved fiber.

## Do robust peaks imply a reliable chart decision?

We pair an anchor map with its own terminal-cue readout at the same layer and contrast. The Gaussian density is evaluated along the first training anchor principal component on {{DEPTH_GRID}} nodes within ±{{DEPTH_BOUND}} training standard deviations. We require exactly two qualifying interior maxima of the pooled marginal density, each with prominence at least {{DEPTH_PROMINENCE_PC}}% of the peak density. The rule fits no separate density for either sense. The held-out sense medians must be at least {{DEPTH_SEPARATION_SD}} training standard deviations apart. Each sorted peak must lie within {{DEPTH_MATCH_SD}} standard deviations of its matched median. Let $I(G)$ denote this indicator for the full evaluation roster $G$ of families. Robust survival requires the original indicator and the indicator from each whole-family deletion,

$$
R_{k,c}(\ell)=I(G)\prod_{g\in G} I(G\setminus\{g\}).
$$ {#eq:peak-stability}

All deletions reuse the training frame, bandwidth and grid. A constant training chart has no scale for this test and is ineligible. The matching rule excludes small oscillations unrelated to the sense medians. Chaudhuri and Marron studied the significance of derivative signs over location and smoothing scale [@chaudhuri1999]. Genovese and colleagues separate mode discovery from inference on Hessian eigenvalues by splitting the data [@genovese2016]. A population-level claim for our crossed design would additionally need independent material blocks or a model for their sampling. Here prominence and whole-family deletion measure descriptive stability, without simultaneous confidence bands for the modes. A surviving pair of modes describes the density at the *anchor*. The decision criterion in [@eq:reversal] measures the *cue* on the same prompts. The two criteria need not coincide.

At the prespecified bandwidth of {{DEPTH_PRIMARY_H}} training standard deviations, {{JOINT_STABLE_CELLS}} eligible contrast-by-depth cells passed every deletion in [@eq:peak-stability]. Within these cells, {{JOINT_STABLE_FLIPS}} of {{JOINT_STABLE_N}} cue measurements changed preference after the signed fiber was restored. In the remaining {{JOINT_OTHER_CELLS}} cells the corresponding count was {{JOINT_OTHER_FLIPS}} of {{JOINT_OTHER_N}}. The observed block span for cells that failed the reference stability criterion was {{JOINT_OTHER_DEPTH_SPAN}}. The raw group comparison does not adjust for the distribution of depths. The same held-out prompt contributes at several depths. These counts describe observed coexistence across the roster. The family-paired endpoint comparison below supplies the sampling-unit sensitivity analysis. A density plot alone provides neither the output direction nor the sign of the residual required to predict a reversal.
