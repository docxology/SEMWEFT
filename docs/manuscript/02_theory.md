# From an ordered process to a semantic field

## What carries the intensity?

Let $h_i\in\mathbb R^N$ denote a hidden state extracted at a specified token position, layer, and training checkpoint. Fix a chart $\pi:\mathbb R^N\to B\subseteq\mathbb R^d$, with $d\in\{1,2\}$. The units of the color bar follow from the observation. Counting visits yields mass per unit chart length or area. Averaging a separately defined score over visits yields units of that score. In a region with sparse visits the second quantity can have large sampling uncertainty even when the plotted colors appear smooth. We label the two quantities occupation density and semantic intensity throughout the figures.

For an interpolated hidden path $h:[0,T]\to\mathbb R^N$, write $b(t)=\pi(h(t))$. The probability of occupying a measurable region $\Omega$ and the corresponding smoothed density are

$$
\mu_b(\Omega)=\frac{1}{T}\int_0^T \mathbf{1}_{\Omega}(b(t))\,dt,\qquad
\rho_\ell(u)=\frac{1}{T}\int_0^T K_\ell(u-b(t))\,dt .
$$ {#eq:occupation}

Here $K_\ell$ is a normalized isotropic Gaussian of standard deviation $\ell$ in chart units. Repeated visits and slow passages add dwell mass in [@eq:occupation]. A corpus of unrelated prompts defines an empirical distribution over prompts; assigning a temporal order to those prompts requires an additional sampling model. Token position, layer depth and optimizer step are three distinct orderings. A fixed layer observed at successive prefixes supplies a token trajectory. Repeated checkpoints evaluated on the same probes supply a learning trajectory.

The semantic intensity is a regression on the chart. For observations with chart locations $b_i$, scores $s_i$ and nonnegative clock or sampling weights $a_i$ that sum to unity,

$$
\rho_\ell(u)=\sum_i a_i K_\ell(u-b_i),\qquad
\bar s_\ell(u)=\frac{\sum_i a_i K_\ell(u-b_i)\,s_i}{\rho_\ell(u)} .
$$ {#eq:intensity}

The second expression in [@eq:intensity] is the Nadaraya–Watson local-constant estimator of the score given the chart location, with the observation clock supplying the weights [@nadaraya1964; @watson1964]. The continuous-time version replaces the sums by time integrals. With segment midpoints, each segment carries the mean of its endpoint scores. The denominator is the local occupation weight and determines where an estimate has support. A Gaussian kernel is positive everywhere, so a masked cell reports insufficient support or numerical underflow. When the score is a log-odds, $\bar s_\ell$ is a local mean of pairwise log-odds. A mean of log ratios generally differs from the log ratio of mean token probabilities. Uniform weight per prefix gives a longer passage more influence. The passage-balanced alternative gives every passage the same total weight, divided equally among its prefixes. A family-balanced weighting is the appropriate choice when the inferential target is a new family. Visit counts, within-passage transitions and time-weighted midpoints are different discrete supports, and each displayed surface names its own. With per-axis bandwidths the kernel is a product of Gaussians with a diagonal bandwidth matrix. It is isotropic in coordinates divided by those bandwidths.

A directed companion of the heatmap weights each observation by velocity. For a differentiable path, its smoothed current and divergence satisfy

$$
J_\ell(u)=\frac{1}{T}\int_0^T \dot b(t)K_\ell(u-b(t))\,dt,\qquad
\nabla\!\cdot J_\ell(u)=\frac{K_\ell(u-b(0))-K_\ell(u-b(T))}{T}.
$$ {#eq:current}

The identity follows by differentiating the kernel along the path. It is a smoothed instance of the weak transport identity for occupation measures [@lasserre2008]. Here the clock may index tokens or layers, so the identity describes an ordered path without positing a physical dynamics for the model. An arrow in a current plot is a signed displacement per unit time per unit chart volume. A local velocity estimate would be $J_\ell/\rho_\ell$ under a support mask and has different units. Neither is a transition probability. For observations $(t_i,b_i)$ we evaluate the kernel at each segment midpoint. The masses for $\rho_\ell$ are $\Delta t_i/T$ and the vector weights for $J_\ell$ are $\Delta b_i/T$. The endpoint formula holds for the continuous definition; midpoint quadrature approximates its divergence. Under $b^{\mathrm{rev}}(t)=b(T-t)$ the occupation is identical and the current changes sign. These identities also hold for the sampled rule when the reversed path inherits the reversed segment durations. For a closed path, the endpoint terms cancel; circulation can still be nonzero. If the path retraces itself with the same dwell measure, opposite currents can cancel as well. A measured current therefore constrains direction while allowing multiple ordered histories.

## A chart and its fiber

Take a linear chart with orthonormal columns $V\in\mathbb R^{N\times d}$ and an orthonormal complement $Q$. Its ambient projector is $P=VV^\top$; where several charts appear, a subscript on $P$ names the rank, the cut or the fixed frame of its chart. Centering at the training mean $\bar h$ gives

$$
b=V^\top(h-\bar h),\qquad z=Q^\top(h-\bar h),\qquad h=\bar h+Vb+Qz .
$$ {#eq:lift}

All lifts of one point $b$ lie on the affine fiber $\bar h+Vb+\ker V^\top$. Adding any curve $Q\eta(t)$ changes the hidden process while preserving $b(t)$ and every base-space quantity in [@eq:occupation] and [@eq:current]. This is a constructive non-identifiability result. For principal component analysis (PCA), large explained variance quantifies preserved second moment; its ordering contains no label-recovery objective. Our {{SYN_DIM}}-coordinate control puts label dependence into a low-variance axis, fits the chart on training observations, and evaluates recognition on new draws.
