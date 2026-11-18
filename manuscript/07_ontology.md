# Ontology and units {#sec:ontology}

Every point has an observation identity. The symbols below specify which quantities share a coordinate system or a clock.

| Symbol | Object | Domain or units | Operational meaning |
|:---|:---|:---|:---|
| $h$ | Hidden state | Vector in the decoder's final normalized feature space | One vector per observed prefix |
| $P, b$ | Display frame and point | Orthonormal columns; coordinates in model units | Center on training data, then project |
| $F_b$ | Affine fiber | Inverse image of a fixed display point | A residual specifies a particular hidden lift within the fiber |
| $\rho_\ell(u)$ | Occupation density | Probability per unit length or area | Normalized kernel estimate at bandwidth $\ell$ |
| $s_\ell(u)$ | Semantic intensity | Natural log-odds | Kernel average of a named continuation contrast |
| $J_\ell(u)$ | Directed current | Displacement per unit time and chart volume | Kernel-weighted segment displacement divided by total duration |
| $\Delta,\sigma,\ell$ | Mixture scale | Coordinates of the calibrated field | Component separation, within-component SD, kernel SD |
| $G_i$ | Frame change | Orthogonal matrix on patch $i$ | Change both coordinates and readout coefficients |
| $R_{ie}$ | Restriction | Linear map into an overlap space | Compare two incident patches in a common stalk |
| $\delta s$ | Gluing residual | Difference of restricted measurements | Zero for a compatible assignment |
| $t$ | Prefix position | Token index in a fixed input | Teacher-forced prefix with exact token ID |
| $k$ | Training time | Completed optimizer updates | Same held-out probes at each checkpoint |
| $j$ | Edit decision | Step in a prospective fixture | Current file, chosen patch, updated file |
| $c$ | Historical revision | First-parent integration event | Frozen function source and persistent token spans |
| $V_d, A_d$ | State variance and readout alignment | Dimensionless fractions | Training-state energy and squared readout norm preserved by the same projector |
| $R_d^2$ | Held-out coefficient of determination | Dimensionless, at most one | Evaluate the fixed chart prediction against measured decoder contrasts on held-out cues |
| $d_g$ | Paired block difference | Natural units of the endpoint | Subtract the reference arm within the same seed, family or fixture |
| $N_{\mathrm{eff},F}(u)$ | Local family support | Effective number of prompt families | Inverse concentration of the normalized kernel mass across families at a chart location |
| $h_{itk}$ | Residual state | Prompt × prefix × completed block | Embedding at depth zero, residual output after subsequent blocks |
| $N, x_{itk}$ | Final normalization and lens state | Original normalized decoder coordinates | Apply the same learned final normalization at every observed residual cut |
| $A, F$ | Chart score and fiber term | Pairwise log-odds in nats | Signed displayed estimate including the intercept, and its complementary contribution |
| $P_*, M(P_*)$ | Fixed frame and visible motion | Orthogonal projector and dimensionless fraction | Compare successive normalized states in one terminal training frame |
| $S_{k,c}(h)$ | Peak survival | Binary decision for a layer, contrast and bandwidth | Require two sense-matched prominent maxima before and after every family deletion |
| $G, s, a$ | Training cohort, seed and arm | Paired intervention roster | Keep each initialization and minibatch schedule together when comparing objectives |

: Objects, display coordinates, and measurements used throughout the paper. {#tbl:ontology}
