## Intervening on a residual and reading the final logits {#sec:suffix}

At the final cue position, the residual stream contains a contribution inside a fitted chart and a complementary vector. A diagnostic lens reads the current state with a fixed vocabulary head. An intervention asks a different experimental question. How does the deployed decoder respond when a component is replaced *here* and every remaining block gets to process the change? The choice of site, perturbation and output metric defines the experiment [@zhang2024patch; @ghandeharioun2024].

::: {.definition #def:suffix-effect title="Propagated fiber effect"}
Fix a prompt, a residual cut, an edited position and a token pair. The propagated effect is the change in the pair's final logit difference when the rest of the decoder runs from the edited state. All earlier positions at the cut retain their recorded values.
:::

Let $H_k$ be the whole sequence at cut $k$, $h$ its cue row, $\bar h_k$ the training mean and $P_k$ the orthogonal chart projector fitted in *raw* cue-residual space. Write $h^{\parallel}=P_k(h-\bar h_k)$ and $h^{\perp}=(I_N-P_k)(h-\bar h_k)$. The mean-fiber clamp replaces $h$ with $\bar h_k+h^{\parallel}$. If $L_{m,k}$ maps the sequence at that cut to the final pairwise logit difference including final normalization, the measured effect is

$$
\delta_{imk}^{F}=L_{m,k}\big(H_k[h\leftarrow\bar h_k+h^{\parallel}]\big)-L_{m,k}(H_k).
$$ {#eq:suffix-effect}

The chart clamp retains $h^{\perp}$ and removes $h^{\parallel}$. The sham leaves the residual unchanged. A seeded perturbation in the complementary subspace controls for edit magnitude. These arms resolve different questions. Chart and fiber have different ranks, the norm control measures sensitivity to a chosen direction, and the sham measures numerical replay error. The normalization used to draw anchor densities and the raw cue coordinates used for [@eq:suffix-effect] have separate training fits. Pair logit differences have a common unit, the nat. An effect on this named pair need not change the highest logit across the vocabulary.

::: {.proposition #prop:suffix-bound title="A sufficient margin for decision stability"}
Let $D$ be the baseline signed final pair margin. Suppose the downstream pair score, as a function of the edited row, has Lipschitz constant $\Lambda$ on the segment connecting that row to its replacement. The preferred member of the pair is preserved whenever $|D|>\Lambda\|\Delta h\|_2$.
:::

The endpoint bound gives $|\delta|\leq \Lambda\|\Delta h\|_2$. With the strict inequality in [@prop:suffix-bound], the interval of possible edited scores excludes zero. A local linear lens could replace $\Lambda$ with a directional derivative only after controlling the variation of that derivative along the entire edit. We instead evaluate both endpoint scores directly. Subspace patching can activate ordinarily weak downstream pathways, so the inference concerns this specific manipulation and these inputs [@makelov2023].

For a depth profile that does not count adjacent blocks as independent experiments, let $a_{mgk}$ be the within-family mean absolute logit shift at cut $k$. Over the measured cuts $k_0<\dots<k_n$, with $\tilde k_j=k_j/K_m$ the fraction of that model's blocks completed, integrating the observed polyline gives

$$
\bar a_{mg}=\sum_{j=1}^{n}\frac{a_{mgk_j}+a_{mgk_{j-1}}}{2}\big(\tilde k_j-\tilde k_{j-1}\big).
$$ {#eq:depth-integral}

The result is measured in nats. We pair arm differences within family before averaging them and report the range after deleting one family. The normalized axis makes the native depth spans comparable. It supplies no correspondence between learned directions or individual blocks.
