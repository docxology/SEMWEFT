## Separating the displayed answers from the scored answers {#sec:factorial-estimands}

Suppose a decoder favors the intended token in the pair {{SB_BAT_TOKENS}} after reading a context for *{{LATE_WORD_BAT}}*. Replacing the alternatives changes two things. The model reads different tokens after *{{LATE_WORD_BAT}}*, and the evaluator compares different rows of its vocabulary head. The replication of the focal anchors on new materials changed both at once [@sec:seal-bat-replication]. The crossed study can separate them by reading several token pairs at **each** answer cue. An alternative that was never offered still has a well-defined next-token logit. Its score measures the decoder on that input, without presuming that it followed the instruction to choose a listed answer.

::: {.definition #def:crossed-margin title="Displayed and scored token pairs"}
Fix the checkpoint, lexical prefix, intended sense and order of the two senses. Let $D_{ab}$ be the final logit of the intended token minus that of the alternative from pair $b$ when the prompt displays pair $a$. The diagonal measures performance on the offered answers. Moving along a row holds the full prompt fixed. Moving along a column holds the scored vocabulary entries fixed.
:::

For two registered pairs $i$ and $j$, changing the display first passes through $D_{ji}$, while changing the scoring rule first passes through $D_{ij}$. Average the two paths. Write $S_{ij}$ for the contribution from changing the displayed text and $W_{ij}$ for the contribution from changing the vocabulary contrast,

$$
\begin{gathered}
S_{ij}=\tfrac{1}{2}[(D_{ji}-D_{ii})+(D_{jj}-D_{ij})],\\
W_{ij}=\tfrac{1}{2}[(D_{ij}-D_{ii})+(D_{jj}-D_{ji})].
\end{gathered}
$$ {#eq:verbalizer-paths}

::: {.proposition #prop:verbalizer-interaction title="The interaction is a state and readout inner product"}
The two contributions sum to the observed diagonal change. The difference between the two display effects equals the difference between the two readout effects. For an affine head this interaction is the inner product of the change in final normalized cue state and the change in signed readout vector.
:::

Let $x_a$ be the final normalized cue state when pair $a$ is displayed, and let $w_b$ and $\beta_b$ be the intended-minus-alternative head vector and bias. Substituting $D_{ab}=w_b^\top x_a+\beta_b$ into [@eq:verbalizer-paths] gives

$$
\begin{gathered}
D_{jj}-D_{ii}=S_{ij}+W_{ij},\\
\zeta_{ij}=(D_{jj}-D_{ij})-(D_{ji}-D_{ii})
       =(w_j-w_i)^\top(x_j-x_i).
\end{gathered}
$$ {#eq:verbalizer-interaction}

The mixed difference in [@eq:verbalizer-interaction] measures how the choice of scored words changes the effect of editing the prompt. Equal diagonal scores can hide a positive display contribution canceled by a negative readout contribution. Large individual contributions can also cancel across contexts, which motivates reporting the mean absolute paired contributions alongside their signed means. Writing $\Delta x=x_j-x_i$, $\Delta w=w_j-w_i$ and $\Delta\beta=\beta_j-\beta_i$, the allocations have the closed forms $S_{ij}=\tfrac{1}{2}(w_i+w_j)^\top\Delta x$ and $W_{ij}=\Delta w^\top\tfrac{1}{2}(x_i+x_j)+\Delta\beta$. Averaging the substitution orders holds the mean head vector fixed for the display term and the mean state fixed for the readout term. This display and readout allocation differs from the exact chart and fiber decomposition of one state in [@prop:qwenreadout], which averages no substitution orders, and from the order-averaged chart and fiber allocation of a donor edit in [@sec:component-interactions]. The algebra in [@prop:verbalizer-interaction] uses only four observed margins. It makes no assumption about how the transformer computed its change in state. The terms have units of nats and can be compared across words in those units even when their vocabulary vectors differ. Changing the scored pair is an analyst's change to the measurement. Changing the displayed pair is an intervention on the model's text input [@holtzman2021; @sclar2024].

### How many coordinates suffice for all the verbalizers?

::: {.proposition #prop:head-rank title="Minimum dimension for simultaneous affine readouts"}
Let $U$ have the signed vocabulary-weight differences for a word as its columns, with one fixed bias per contrast. A linear chart $V^\top x$ determines every margin at every head input $x\in\mathbb R^N$ exactly if and only if the column space of $U$ is contained in that of $V$. The smallest such chart has dimension equal to the rank of $U$.
:::

Two states have identical chart coordinates precisely when their difference lies in $\ker V^\top$. Their margins agree on the entire fiber precisely when this difference is also in $\ker U^\top$. Taking orthogonal complements gives [@prop:head-rank]. An orthonormal basis of the column space of $U$ attains the bound. This extends the single-contrast construction in [@prop:readoutaxis]. For a nonzero $U$ with singular values in decreasing order, the smallest fraction of squared readout norm missed by any rank-two orthogonal projector $P$ is

$$
\eta_2=\min_{P}\frac{\|(I_N-P)U\|_F^2}{\|U\|_F^2}
=\frac{\sum_{j>2}\sigma_j(U)^2}{\sum_{j\geq1}\sigma_j(U)^2}.
$$ {#eq:head-rank-energy}

The minimizing plane spans the two leading left singular vectors [@eckartyoung1936]. In an exploratory weight-only audit we read the registered token rows from each frozen vocabulary head, converted their stored binary values to exact rationals, and formed the Gram matrix of the {{FX_PAIRS}} differences for each word. The observed rank across {{HEAD_RANK_PANELS}} word–checkpoint combinations was {{HEAD_RANK}}. Even the optimal plane in [@eq:head-rank-energy] omitted {{HEAD_RANK_ENERGY_MIN}}% to {{HEAD_RANK_ENERGY_MAX}}% of the squared readout norm across panels. This constrains the simultaneous reproduction of numerical margins for unrestricted head inputs. A lower-dimensional chart can still reproduce choices, or approximate all margins closely on a restricted set of states. The reported fraction weights directions in feature space equally and uses no prompt activations or corpus frequencies. It is the omitted weight energy of the best plane under a Euclidean feature metric. It is neither the fraction of observed margin lost nor a lower bound on empirical error. A full rank is also the expected outcome for generic contrasts, so the informative quantity is the magnitude of the residual spectrum.

The companion quantity uses the activations. For a fixed orthogonal projector $P$, a head input $x$ centered at the calibration center, and its second moment $\Sigma$ about that center, the mean sum of squared errors of the frozen projected head is

$$
\mathbb E\,\lVert U^\top(I_N-P)x\rVert^2=\operatorname{tr}\!\left\{U^\top(I_N-P)\,\Sigma\,(I_N-P)U\right\}.
$$ {#eq:head-error-trace}

Using the calibration center keeps any shift of the evaluation mean inside $\Sigma$. The analysis package computes [@eq:head-error-trace] with per-contrast error and sign agreement. The compact records hold chart coordinates and logits. Applying it needs head inputs, which a later replay retained for the component battery [@sec:raw-state-checks]. Reduced-rank regression would give a fitted multivariate comparator whose held-out loss complements the weight-only bound [@izenman1975]. On a finite roster a generic projection distinguishes distinct states, and an unrestricted lookup decoder could then recover every margin. Predictive claims therefore need a restricted reader and held-out evaluation. The rank here characterizes head-row differences for chosen verbalizers of a single binary distinction. Multiway concept geometry requires a model of the relationships among categories [@park2025categorical].
