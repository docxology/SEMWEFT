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
| $H_{mc}(B,h), R_c(h)$ | Single-model and joint peak criteria | Binary outcome on matched family sets | Test each map within its own frame and preserve the pairing of model observations |
| $H_k[h\leftarrow r]$ | Residual-row replacement | Sequence state at a completed block | Change the cue row while retaining the other positions |
| $L_{m,k},\delta^F_{imk}$ | Downstream score and intervention effect | Final logit difference in nats | Run the remaining decoder from the intact and edited states |
| $A_{mg}$ | Integrated absolute effect | Nats per normalized depth span | Trapezoidal depth average for one model and one prompt family |
| $T_F, T_C$ | Matched donor operators | Edited raw cue residual | Exchange the fiber or the chart between a donor and a recipient |
| $Z_-, Z_+$ | Matched sense coordinates | One coordinate per sense on the frozen training axis | Pair by prompt format and clue index before marginalizing |
| $D_{iB}$ | Matched donor specificity | Final intended-token logit difference in nats | Compare opposite and same donor senses from one alternative clue under the same component transfer |
| $q$ | Paired fiber displacement length | Euclidean norm in model residual units | Scale both donor displacements to the shorter observed length |
| $C_s(t)$ | Sign-assignment multiplicity | Integer count indexed by signed total and number of seeds | Propagate each assignment to both signs of the next paired count difference |

: Objects, display coordinates, and measurements used throughout the paper. {#tbl:ontology}
