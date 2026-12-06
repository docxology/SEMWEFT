## When a measured dose grid misses a preference change {#sec:decision-windows}

At the terminal cut the normalizing divisor in [@eq:terminal-dose] is shared by the candidate tokens and is positive. In the bias-free heads used here, the winner consequently depends only on the affine numerator gap. This permits a retrospective question about the registered dose experiment. Over what fraction of each matched edit do the donor arms produce different token winners, including fractions between the acquired forward passes?

::: {.proposition #prop:decision-window title="Disagreement along two matched terminal edits"}
Suppose the token gap in each donor arm has the form $(a+c_j\xi)/\operatorname{rms}_j(\xi)$ with $\operatorname{rms}_j(\xi)>0$. The arms share the recipient intercept $a$. Their region of strict disagreement over the unit dose range is empty or a single interval, with ties excluded.
:::

$$
\mathcal W=\{\xi\in[0,1]:(a+c_s \xi)(a+c_o \xi)<0\},\qquad
\lvert\mathcal W\rvert=\int_0^1 \chi_{\mathcal W}(\xi)\,d\xi .
$$ {#eq:decision-window}

Here $\chi_{\mathcal W}$ is the indicator of strict disagreement. Each affine gap can change sign only at its own root. With a nonzero common initial gap, disagreement starts when the earlier in-range root changes an arm's sign and ends if the other arm also changes sign. With a zero common gap, the slopes determine both signs throughout the interior. An identically zero arm gives no strict disagreement. This proof requires a positive divisor and equal token biases, or a bias-free head. A bias difference outside the normalization introduces an additional dose-dependent term when the divisor is cleared.

We ordered the roots using exact rational representations of the archived floating-point coefficients. The displayed boundaries are rounded. The independent forward-pass winners agreed with the formula for {{WINDOW_MATCH}} of {{WINDOW_SAMPLE}} paired-arm decisions. Each decision compares the winners of the two donor arms for one donor pair at one of the {{LG_DOSE_GRID}} sampled doses. Across {{WINDOW_N}} matched donor cases, {{WINDOW_POS}} had a positive-length disagreement interval, and the registered acquisition grid missed {{WINDOW_HIDDEN}} of those intervals [@tbl:decision-windows]. That is {{LG_DOSE_MISSED_PC}}% of the positive-length intervals and {{LG_DOSE_MISSED_ALL_PC}}% of all matched paths. A window length is a fraction of the chosen edit path. It carries no sampling probability unless a distribution over doses has also been specified. At earlier layers the remaining nonlinear decoder blocks preclude this affine-root argument.
