# From an ordered process to a semantic field

## What carries the intensity?

Let $h_i\in\mathbb R^D$ denote a hidden state extracted at a specified token position, layer, and training checkpoint. Fix a chart $\pi:\mathbb R^D\to B\subseteq\mathbb R^d$, with $d\in\{1,2\}$. The units of the color bar follow from the observation. Counting visits yields mass per unit chart length or area. Averaging a separately defined score over visits yields units of that score. In a region with sparse visits the second quantity can have large sampling uncertainty even when the plotted colors appear smooth. We label the two quantities occupation density and semantic intensity throughout the figures.

For an interpolated hidden path $h:[0,T]\to\mathbb R^D$, write $b(t)=\pi(h(t))$. The probability of occupying a measurable region $A$ and the corresponding smoothed density are

$$
\mu_b(A)=\frac{1}{T}\int_0^T \mathbf{1}_{A}(b(t))\,dt,\qquad
\rho_\ell(u)=\frac{1}{T}\int_0^T K_\ell(u-b(t))\,dt .
$$ {#eq:occupation}

Here $K_\ell$ is a normalized isotropic Gaussian of standard deviation $\ell$ in chart units. Repeated visits and slow passages add dwell mass in [@eq:occupation]. A corpus of unrelated prompts defines an empirical distribution over prompts; assigning a temporal order to those prompts requires an additional sampling model. Token position, layer depth and optimizer step are three distinct orderings. A fixed layer observed at successive prefixes supplies a token trajectory. Repeated checkpoints evaluated on the same probes supply a learning trajectory.

A directed companion of the heatmap weights each observation by velocity. For a differentiable path, its smoothed current and divergence satisfy

$$
J_\ell(u)=\frac{1}{T}\int_0^T \dot b(t)K_\ell(u-b(t))\,dt,\qquad
\nabla\!\cdot J_\ell(u)=\frac{K_\ell(u-b(0))-K_\ell(u-b(T))}{T}.
$$ {#eq:current}

The identity follows by differentiating the kernel along the path. For observations $(t_i,b_i)$ we evaluate the kernel at each segment midpoint. The masses for $\rho_\ell$ are $\Delta t_i/T$ and the vector weights for $J_\ell$ are $\Delta b_i/T$. The endpoint formula holds for the continuous definition; midpoint quadrature approximates its divergence. Under $b^{\mathrm{rev}}(t)=b(T-t)$ the occupation is identical and the current changes sign. These identities also hold for the sampled rule when the reversed path inherits the reversed segment durations. For a closed path, the endpoint terms cancel; circulation can still be nonzero. If the path retraces itself with the same dwell measure, opposite currents can cancel as well. A measured current therefore constrains direction while allowing multiple ordered histories.

## Why a peak disappears

Consider two equally weighted univariate Gaussians, both with variance $\sigma^2$, whose centers are $-a$ and $+a$. Convolution with a Gaussian of bandwidth $\ell$ gives the same two centers and variance $v^2=\sigma^2+\ell^2$. Writing $\phi_v$ for a centered Gaussian density gives

$$
p_\ell(x)=\tfrac12\phi_v(x-a)+\tfrac12\phi_v(x+a)
=\frac{\exp[-(x^2+a^2)/(2v^2)]}{\sqrt{2\pi}v}\cosh(ax/v^2).
$$ {#eq:mix}

At a stationary point the log derivative vanishes. Its fixed-point equation and the center curvature are

$$
x=a\tanh(ax/v^2),\qquad
p_\ell''(0)=p_\ell(0)\frac{a^2-v^2}{v^4}.
$$ {#eq:bifurcation}

On the positive half-line the right-hand side of [@eq:bifurcation] is increasing and strictly concave for $a>0$, with initial slope $a^2/v^2$ and finite asymptote $a$. Thus there are two distinct maxima exactly when $2a>2\sqrt{\sigma^2+\ell^2}$. At equality there is one flat-topped maximum at zero. For Gaussian KDE this boundary describes the **expected** estimator under this population. Finite samples add fluctuations. Unequal masses move the critical separation and the maxima generally move away from the component means. Ray and Lindsay characterize critical points of broader Gaussian mixtures, and Silverman treats bandwidth as a parameter governing empirical modality [@raylindsay2005; @silverman1981].

A fitted density with parameters $\theta$, a reported point, and a counted mode answer three different questions. For observations $x_i$ and an estimated density $\hat p$ they can be written

$$
\hat\theta\in\operatorname*{arg\,max}_{\theta}\sum_{i=1}^{n}\log p_\theta(x_i),
\qquad
\hat x\in\operatorname*{arg\,max}_{x}\hat p(x),
\qquad
\mathcal M(\hat p)=\{x:\ x\text{ is a strict local maximum of }\hat p\}.
$$ {#eq:objectives}

Reporting one global maximizer in [@eq:objectives] discards the other modes by construction. Estimating a single Gaussian can absorb multiple source populations into one wide component. A bandwidth can merge modes even with unlimited data, as [@eq:bifurcation] illustrates. With finite samples a rare component of mass $w$ can be absent entirely with probability $(1-w)^n$. Finally, a two-component likelihood can converge to a stationary solution determined by initialization. In fixed-variance Gaussian EM, equal means produce equal-shaped conditional densities. Both updated means then equal the sample mean at every iteration. This invariant subspace provides an exact diagnostic initialization. The synthetic fit also runs asymmetric starts and retains the best attained training likelihood. Jin and colleagues exhibit poor local optima even for some well-separated mixtures with at least three components [@jin2016]. Our two-component coincident-start control tests a specific invariant initialization. The common known variance prevents a component from concentrating on a single observation; the fit still carries no proof of global optimality [@dempster1977].

The phase study treats the maxima of the underlying generating density as targets. A recovered sample must have the same number of interior peaks, each with absolute prominence at least $0.005$, and an order-preserving match within $0.6\sigma$. Both requirements matter. An over-rough estimate can place small extra maxima near isolated samples; a broad fit can give plausible validation likelihood while omitting a real mode. The [@eq:bifurcation] boundary applies to the symmetric population slice. Other slices use numerical maxima of the exact unequal-weight density. Pointwise binomial intervals describe replicate uncertainty in a fixed cell; bandwidths share the same sampled observations.

With right-component mass $0.06$, separation $5\sigma$ and bandwidth $0.5\sigma$, an independent size sweep used 64 samples per size. Recovery increased from 29/64 at $n=64$ (pointwise Wilson 95% interval 0.34–0.57) to 61/64 at $n=1024$ (0.87–0.98). The intermediate counts at $n=128,256,512$ were 45, 44 and 56. Among replicates with exactly two detected peaks, the median of the larger of the two absolute location errors was respectively $0.40,0.38,0.35,0.22,0.16$ in units of $\sigma$. Those conditional denominators were 46, 59, 58, 59 and 63; dividing each recovery count by all 64 replicates retains missing and extra peaks in the failure rate.

## A lift, a frame and a compatibility test

Take a linear chart with orthonormal columns $P\in\mathbb R^{D\times d}$ and an orthonormal complement $Q$. Centering at $m$ gives

$$
b=P^\top(h-m),\qquad z=Q^\top(h-m),\qquad h=m+Pb+Qz .
$$ {#eq:lift}

All lifts of one point $b$ lie on the affine fiber $m+Pb+\ker P^\top$. Adding any curve $Q\eta(t)$ changes the hidden process while preserving $b(t)$ and every base-space quantity in [@eq:occupation] and [@eq:current]. This is a constructive non-identifiability result. For PCA, large explained variance quantifies preserved second moment; its ordering contains no label-recovery objective. Our four-coordinate control puts label dependence into a low-variance axis, fits the chart on training observations, and evaluates recognition on new draws.

For a two-coordinate fiber use $z_i$ at vertex $i$ and an orthogonal transport $U_{ij}$ from vertex $i$ to vertex $j$. Changing frames by independent rotations $G_i,G_j\in SO(2)$ transforms each local fiber and edge residual as

$$
z_i'=G_i z_i,\qquad U_{ij}'=G_j U_{ij}G_i^\top,\qquad
z_j'-U_{ij}'z_i'=G_j(z_j-U_{ij}z_i).
$$ {#eq:gauge}

The Euclidean residual norm survives the change of coordinates. Rotating a whole plot once tests only a single shared frame; [@eq:gauge] permits a different rotation at each vertex. In the smooth charted model $U_{ij}$ may discretize a chosen connection. The data pipeline must define or estimate those maps before making claims about transport in an empirical model. Here the synthetic example supplies the maps and checks covariance directly. Gauge-equivariant constructions likewise require an explicit group action and transformation law for the observables [@cohen2019].

A cellular sheaf on a graph assigns a vector space to each vertex and edge, and a linear restriction map from each incident vertex to its edge. A proposed family of local coordinates $s=(s_i)$ is globally compatible exactly when its oriented coboundary vanishes on every edge. The energy below collects the squared discrepancies [@curry2014; @hansen2019].

$$
(\delta s)_{e:i\to j}=R_{j e}s_j-R_{i e}s_i,\qquad
\mathcal E(s)=\sum_{e}\| (\delta s)_e\|^2,\qquad
s\in\ker\delta\ \Longleftrightarrow\ \mathcal E(s)=0 .
$$ {#eq:sheaf}

For a triangle, choose vertex frames $G_i$ and edge frames $H_e$ with restrictions $R_{ie}=H_eG_i^\top$. A shared physical vector $v$ defines local sections $s_i=G_iv$. Multiplying out [@eq:sheaf] gives $H_ev-H_ev=0$ on every edge. A local perturbation at one vertex generates equal-norm discrepancies on its two incident edges and zero on the opposite edge. Edge-frame rotations preserve all discrepancy norms. This example specifies each stalk, map and gluing condition. Inferring such objects from an LM would require independently justified overlapping observations and mappings between them.


For the synthetic lift we also reconstructed each physical fiber coordinate from its rotated representation and co-rotated a unit linear readout. Across all 361 states, both reconstruction and scalar-prediction discrepancies were below $10^{-12}$. A frame-dependent change in the plotted coordinate can therefore coexist with agreement in a specified prediction.
