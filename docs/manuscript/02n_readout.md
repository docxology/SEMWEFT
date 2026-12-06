## A chart for one named decision

Jolliffe gave regression examples in which a component with a small eigenvalue carries substantial predictive information [@jolliffe1982]. A decoder with known output weights lets us examine this distinction directly. The measurements here use the terminal cue states of the single-token study [@sec:context]. The leading {{Q_DIM}} principal components of the terminal cue retain {{R_VAR2}}% of training variance. Whether they preserve the decoder's distinction between *{{Q_FIRST}}* and *{{Q_SECOND}}* depends on where the contrast vector points. We measured three quantities for each identifiable training-PCA cut. Let $X$ hold the training states centered on their training mean, $P_d$ be the rank-$d$ orthogonal projector, and $w$ be the difference of the two output-weight vectors. The first fraction measures variation among states. The second measures the orientation of this particular readout. The third measures prediction error relative to variation among the held-out logits.

$$
\nu^X_d=\frac{\lVert X P_d\rVert_F^2}{\lVert X\rVert_F^2},\qquad
\nu^w_d=\frac{\lVert P_d w\rVert^2}{\lVert w\rVert^2},\qquad
R_d^2=1-\frac{\sum_{i\in H}(s_i-\hat s_{i,d})^2}{\sum_{i\in H}(s_i-\bar s_H)^2}.
$$ {#eq:alignment}

Here $H$ indexes the held-out cue states and $s_i$ is the measured token logit difference. For prediction, $\hat s_{i,d}$ uses the training intercept from the frozen head and the chart term from [@prop:qwenreadout]. The slope and intercept stay fixed throughout the sweep in [@fig:readout-sweep]. The first two fractions in [@eq:alignment] are nondecreasing across nested PCA subspaces. Signed readout errors can cancel across discarded coordinates, so the same monotonicity does not follow for the held-out coefficient.

::: {.proposition #prop:readoutaxis title="A sufficient axis for an affine contrast"}
For a nonzero readout vector $w$, the coordinate along $w/\lVert w\rVert$ and the training intercept determine the entire affine contrast of any final-normalized state.
:::

Indeed, projecting a centered state onto that line preserves its inner product with $w$. This provides a positive control for the algebra of [@prop:qwenreadout]. Its axis is chosen with the output weights in hand. It measures how economically this one decision can be displayed.

::: {.proposition #prop:conditional-risk title="Readout error at a fixed chart resolution"}
For a square-integrable token contrast $s$ and displayed coordinate $b$, write $\bar s(b)=\mathbb E[s\mid b]$. For every square-integrable chart reader $g$, expected squared error splits into conditional variance and squared deviation from the conditional mean as in [@eq:conditional-risk].
:::

$$
\mathbb E[(s-g(b))^2]=\mathbb E[\operatorname{Var}(s\mid b)]+\mathbb E[(\bar s(b)-g(b))^2].
$$ {#eq:conditional-risk}

Expand the square after adding and subtracting $\bar s(b)$. Its cross term vanishes because $s-\bar s(b)$ has conditional mean zero given $b$. The first term in [@eq:conditional-risk] measures variation among states sharing a displayed coordinate under the specified sampling distribution. The second measures the cost of the chosen reader. Our fixed head restricted to PCA gives one such reader. Its empirical error can include both terms, so that error alone cannot identify the best prediction attainable from the displayed coordinates [@prop:conditional-risk].

On the frozen {{Q_MODEL_BASENAME}} capture, the first principal component explains {{R_VAR1}}% of training-state variance, contains {{R_ALIGN1}}% of the squared readout norm and reaches held-out $R^2={{Q_R_ONE}}$. The displayed plane’s score is {{Q_R_TWO}}. All {{R_RANK}} nonzero training components together account for {{R_ALIGN_ALL}}% of the squared readout norm and reach {{R_FULL}} on held-out families. The decoder-aligned line carries {{R_ORACLE}}% of training-state variance yet reproduces the measured held-out contrast with a root mean square error of {{R_RMSE}} nats. The closure check uses finite-precision states and scores. These are descriptive results for {{Q_TRAIN}} training and {{Q_TEST}} held-out cues with a fixed vocabulary pair. They offer no basis for picking the best dimension on future prompts.

The reusable trajectory analysis also admits a different observation unit. We passed all {{R_PREFIX}} captured prefix states through its example profile, fitted the chart to {{R_PT}} training prefixes, and evaluated {{U_PREFIX}} held-out prefixes across {{Q_TEST}} separate paths. Its planar prediction of the prefix contrast had held-out $R^2={{R_PREF_R2}}$, where zero denotes prediction by the held-out mean in [@eq:alignment]. Restoring the signed fiber gave a maximum absolute discrepancy of {{R_ERR}} nats from the stored prefix readouts. The terminal-cue result and this prefix result use different training observations and evaluation positions. They quantify the consequence of declaring what a point on the heatmap represents.

The distinction has a precedent in representation comparison. Kornblith and colleagues show how a similarity measure's invariances constrain what can be learned from wide activations and few examples [@kornblith2019]. A single high-variance chart can conflate the overall organization of a representation with an individual output function. Hewitt and Liang's control tasks test how much a trained probe can memorize [@hewitt2019]. Ravichander and colleagues exhibit features that probes can extract even when a task does not require them [@ravichander2021]. Here the centroid probe reads the anchored word, while the fixed vocabulary head acts later at the cue. The aligned line answers a question about that head. A causal claim about the coordinates driving sense resolution earlier in the network would require interventions at those earlier positions and measurements of their downstream consequences.
