## Rotating the measured lexical plane {#sec:angular-fields}

The leading principal coordinate maximizes calibration variance. It need not preserve the modal structure of a held sample. The sensitivity of a fitted principal subspace to a change in the calibration covariance depends on its eigenvalue gap [@yu2015daviskahan]. Our evaluation deletions hold the fitted axes fixed, so they leave this source of chart uncertainty unmeasured. Projection pursuit uses variation across views to find unexpected structure [@friedman1974projection]. Here the earlier and later prompt materials are fixed in advance. We sample the entire angular grid and retain every outcome so the reader can see how narrowly any successful view is localized. This retrospective analysis reuses the anchor states from the crossed-material study [@sec:material-crossing].

::: {.definition #def:angular-incidence title="Finite angular peak incidence"}
Let $b$ contain the leading calibration principal scores divided by their respective calibration standard deviations. For each unoriented line $e_\theta$, let $I_\ell(e_\theta^\top b)$ indicate that the held projection passes the previous sense-matched peak rule at width $\ell$. On the specified angular grid $\Theta$, the incidence is
:::

$$
\bar I_\ell(\Theta)=\frac{1}{\operatorname{card}(\Theta)}\sum_{\theta\in\Theta} I_\ell(e_\theta^\top b),\qquad
e_\theta=(\cos\theta,\sin\theta)^\top .
$$ {#eq:angular-incidence}

Whitening sets the relative units of the principal coordinates. Uniform angles in this plane generally weight the directions differently from uniform angles before whitening. Each word and cut has its own fit. An unresolved calibration plane yields an undefined result. We repeated the sweep after shifting the grid by {{ANG_OFFSET}} of an interval. As a separate description of the planar sense clouds we computed the empirical energy contrast, twice the mean between-sense distance minus the within-sense mean distances for the respective groups, including the diagonal zeros [@szekely2013energy]. This quantity is invariant to an orthogonal change of the whitened basis. It measures distributional separation, which can occur without distinct density maxima [@silverman1981].

At the published width of {{ANG_WIDTH}} calibration SD, the later-format, later-clue *seal* panel passed in {{ANG_LATE}} of {{ANG_COUNT}} tested terminal directions in each checkpoint. The *bat* material cells retained their matches in {{ANG_MIN}} to {{ANG_MAX}} directions. Rotating a single projection can therefore remove a successful *bat* match, whereas the missing *seal* match survived the entire angular sensitivity check. The numerical audit independently reconstructed {{ANG_CHECKS}} direction decisions. The supplement reports the shifted-grid sensitivity and the energy contrast for every terminal cell [@tbl:angular-fields; @fig:angular-fields].
