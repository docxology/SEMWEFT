## Frames, transport and a compatibility test {#sec:frames-appendix}

For a two-coordinate fiber use $z_i$ at vertex $i$ and an orthogonal transport $U_{ij}$ from vertex $i$ to vertex $j$. Changing frames by independent rotations $O_i,O_j\in SO(2)$ transforms each local fiber and edge residual as

$$
z_i'=O_i z_i,\qquad U_{ij}'=O_j U_{ij}O_i^\top,\qquad
z_j'-U_{ij}'z_i'=O_j(z_j-U_{ij}z_i).
$$ {#eq:gauge}

The Euclidean residual norm survives the change of coordinates. Rotating a whole plot once tests only a single shared frame; [@eq:gauge] permits a different rotation at each vertex. In the smooth charted model $U_{ij}$ may discretize a chosen connection. The data pipeline must define or estimate those maps before making claims about transport in an empirical model. Here the synthetic example supplies the maps and checks covariance directly. Vector diffusion maps give an example in which local frame alignments enter a data-dependent connection [@singer2012vdm]. The affine fibers of a single global projection are parallel translates of its kernel, so independently chosen local frames are extra structure that an empirical pipeline would have to estimate. Gauge-equivariant constructions likewise require an explicit group action and transformation law for the observables [@cohen2019].

A cellular sheaf on a graph assigns a vector space to each vertex and edge, and a linear restriction map from each incident vertex to its edge. A proposed family of local coordinates $s=(s_i)$ is globally compatible exactly when its oriented coboundary vanishes on every edge. The energy below collects the squared discrepancies [@curry2014; @hansen2019].

$$
(\delta s)_{e:i\to j}=R_{j e}s_j-R_{i e}s_i,\qquad
\mathcal E(s)=\sum_{e}\| (\delta s)_e\|^2,\qquad
s\in\ker\delta\ \Longleftrightarrow\ \mathcal E(s)=0 .
$$ {#eq:sheaf}

For a triangle, choose vertex frames $O_i$ and edge frames $H_e$ with restrictions $R_{ie}=H_eO_i^\top$. A shared physical vector $b$ defines local sections $s_i=O_ib$. Multiplying out [@eq:sheaf] gives $H_eb-H_eb=0$ on every edge. A local perturbation at one vertex generates equal-norm discrepancies on its two incident edges and zero on the opposite edge. Edge-frame rotations preserve all discrepancy norms. This example specifies each stalk, map and gluing condition. Inferring such objects from a language model would require independently justified overlapping observations and mappings between them.


For the synthetic lift we also reconstructed each physical fiber coordinate from its rotated representation and co-rotated a unit linear readout. Across all {{SYN_VERT}} states, the largest reconstruction error was ${{SYN_RECON}}$ and the largest scalar-readout error was ${{SYN_SCALAR}}$. A frame-dependent change in the plotted coordinate can therefore coexist with agreement in a specified prediction.

The synthetic frame and projection controls appear together in [@fig:frames], including the overlap residuals after a local perturbation.

### Which coordinate changes preserve a peak?

A rigid change of basis inside an orthogonal chart leaves its ambient projector unchanged. Reflecting a one-dimensional axis reverses the ordering of the sense medians and of the peak locations together. A general change of coordinate also changes the local unit of length. For a strictly increasing differentiable map $y=g(x)$ with $g'(x)>0$, the density of the same observations in the new coordinate is

$$
p_Y(g(x))=\frac{p_X(x)}{g'(x)} .
$$ {#eq:density-coordinate}

Take a standard normal coordinate and choose its own cumulative distribution as $g$. The change of variables in [@eq:density-coordinate] gives a constant density throughout the open unit interval. Every observation retains its rank, while the original central maximum disappears. For an affine rescaling $y=ax+c$ with $a\ne0$, Gaussian smoothing commutes with the change if the bandwidth is also multiplied by $|a|$. The resulting density rescales by $1/|a|$. This preserves relative prominence, and it explains why we express bandwidth in calibration standard deviations. Each layer uses its own calibrated coordinates. A comparison of peak counts between layers consequently measures recurrence under the declared chart construction. Tracking a single density feature in a common coordinate system would require an alignment between those charts.

The same issue arises when comparing models. For an invertible matrix $T$, replacing $x$ by $Tx$ and a readout vector $w$ by $T^{-\top}w$ preserves every dot product $w^\top x$. A nonorthogonal $T$ can nevertheless change distances and which principal component explains the most variance. Roeder and colleagues derived linear identifiability under conditions on the model family and the diversity of its outputs [@roeder2021]. Nielsen and colleagues bounded a representational dissimilarity by a distance built from model logit differences [@nielsen2026]. Comparing a few selected token pairs over a fixed prompt panel supplies neither the full output comparison nor the rank conditions for such a result. {{PAPER_TITLE}} therefore compares the recurrence of an operational peak criterion across checkpoints. It fits each model's chart in its own residual space.
