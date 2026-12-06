# Mathematical appendix {#sec:math-appendix}

The population example and the frame constructions here are positive controls with known answers. They support the measurement model without entering any empirical count.

## Why a peak disappears

Consider two equally weighted univariate Gaussians, both with variance $\sigma^2$, whose centers are $-a$ and $+a$. Convolution with a Gaussian of bandwidth $\ell$ gives the same two centers and variance $\sigma_\ell^2=\sigma^2+\ell^2$. Writing $\mathcal N(x;\mu,\sigma_\ell^2)$ for the Gaussian density with mean $\mu$ and that variance gives

$$
p_\ell(x)=\tfrac12\mathcal N(x;a,\sigma_\ell^2)+\tfrac12\mathcal N(x;-a,\sigma_\ell^2)
=\frac{\exp[-(x^2+a^2)/(2\sigma_\ell^2)]}{\sqrt{2\pi}\,\sigma_\ell}\cosh(ax/\sigma_\ell^2).
$$ {#eq:mix}

At a stationary point the log derivative vanishes. Its fixed-point equation and the center curvature are

$$
x=a\tanh(ax/\sigma_\ell^2),\qquad
p_\ell''(0)=p_\ell(0)\frac{a^2-\sigma_\ell^2}{\sigma_\ell^4}.
$$ {#eq:bifurcation}

On the positive half-line the right-hand side of [@eq:bifurcation] is increasing and strictly concave for $a>0$, with initial slope $a^2/\sigma_\ell^2$ and finite asymptote $a$. Thus there are two distinct maxima exactly when $2a>2\sqrt{\sigma^2+\ell^2}$. At equality there is one flat-topped maximum at zero. For a Gaussian kernel density estimate (KDE) this boundary describes the **expected** estimator under this population. Finite samples add fluctuations. Unequal masses move the critical separation and the maxima generally move away from the component means. This equal-variance, equal-weight boundary is a special case of classical results on the modes of a mixture of normal distributions [@behboodian1970]. Ray and Lindsay characterize critical points of broader Gaussian mixtures, and Silverman treats bandwidth as a parameter governing empirical modality [@raylindsay2005; @silverman1981].

A fitted density with parameters $\theta$, a reported point, and a counted mode answer three different questions. For observations $x_i$ and an estimated density $\hat p$ they can be written

$$
\hat\theta\in\operatorname*{arg\,max}_{\theta}\sum_{i=1}^{n}\log p_\theta(x_i),
\qquad
\hat x\in\operatorname*{arg\,max}_{x}\hat p(x),
\qquad
\mathcal M(\hat p)=\{x:\ x\text{ is a strict local maximum of }\hat p\}.
$$ {#eq:objectives}

Reporting one global maximizer in [@eq:objectives] discards the other modes by construction. Estimating a single Gaussian can absorb multiple source populations into one wide component. A bandwidth can merge modes even with unlimited data, as [@eq:bifurcation] illustrates. With finite samples a rare component of mass $w$ can be absent entirely with probability $(1-w)^n$ under independent draws. Finally, a two-component likelihood can converge to a stationary solution determined by initialization. In fixed-variance Gaussian expectation–maximization (EM), equal means produce equal-shaped conditional densities. Both updated means then equal the sample mean at every iteration. This invariant subspace provides an exact diagnostic initialization. The synthetic fit also runs asymmetric starts and retains the best attained training likelihood. Jin and colleagues exhibit poor local optima even for some well-separated mixtures with at least three components [@jin2016]. Our two-component coincident-start control tests a specific invariant initialization. The common known variance prevents a component from concentrating on a single observation; the fit still carries no proof of global optimality [@dempster1977].

The phase study treats the maxima of the underlying generating density as targets. A recovered sample must have the same number of interior peaks, each with absolute prominence at least ${{SYN_PROM}}$, and an order-preserving match within ${{SYN_TOL}}\sigma$. Both requirements matter. An over-rough estimate can place small extra maxima near isolated samples; a broad fit can give plausible validation likelihood while omitting a real mode. The [@eq:bifurcation] boundary applies to the symmetric population slice. Other slices use numerical maxima of the exact unequal-weight density. Pointwise binomial intervals describe replicate uncertainty in a fixed cell; bandwidths share the same sampled observations.

At right-component mass {{SYN_W}}, separation {{SYN_SEP}} standard deviations and kernel bandwidth {{SYN_H}} standard deviations, we generated {{SYN_REPS}} independent samples per size. The recovery denominator includes missing and extra modes. The location diagnostic conditions on the subset with the correct count [@tbl:sample_sweep]. Its recovery rates carry pointwise Wilson score intervals [@wilson1927]. Missing every member of the rare component is a different event from failing to detect a mode whose members are present. At the smallest sample size of {{LG_RARE_N}}, the probability of drawing no member is {{LG_RARE_ZERO}}, while {{LG_RARE_REC}} of {{LG_RARE_REP}} samples recovered both modes. Most failures at that size therefore occurred with rare-component members in the sample.

The recovery maps and rare-mode fits in [@fig:peaks] show how sampling, bandwidth and initialization affect the recovered maxima.
