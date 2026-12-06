# Density maxima in the calibrated plane

The later-format, later-clue *seal* panel previously failed the one-dimensional reference test at every sampled angle. In the **planar density** at the same reference width (0.35 calibration SD), both decoders have a single detected maximum whose basin contains all 18 prefixes. At width 0.18 SD the same clouds fragment into four Qwen or six SmolLM2 maxima. A different effect is visible for earlier-format, earlier-clue *bat*: 19 of 36 directions pass in Qwen and 22 in SmolLM2, but their planar surfaces have four and three maxima. Inspect the mode table to see how many first- and second-sense observations reach each basin. [Interactive field and CSV](../editions/html/atlas/angles.html#planar) · [Terminal and layer results](../evidence/planar_results.json)

## Reproduce the estimate

The observations are fixed, previously acquired lexical prefixes, ordered by format, paired clue and sense. Calibration PCA and whitening come from v0.13.0. No additional model forward enters this retrospective geometry analysis. Each field uses an equally weighted isotropic Gaussian kernel for each prefix in the held cell. Coordinates use calibration SD. Density units are inverse squared calibration SD and the log-density curvature units are inverse squared calibration SD. Fields from separate native cuts use separate fits. [Numerical settings](../data/planar_design.json) · [Angular methods](ANGULAR_FIELDS.md)

```sh
python scripts/planar_study.py --check
python scripts/planar_audit.py --check
python scripts/build_angles_atlas.py --check
```

Every full, rank-resolved native cut is measured at the primary width. Terminal controls cover all four registered crossing bandwidths plus nine matched joint omissions at the primary width. Dropping one format and one clue removes both senses and their shared lexical pair, leaving eight prefixes in the fixed chart. These deletions are finite material sensitivities, and repeated cuts and bandwidths reuse the same prompts.

## Fit and check a different point cloud

```python
from semweft.planar_modes import basin_association, fit_modes, gaussian_field

points = [[-2.0, 0.0], [-2.0, 0.1], [2.0, 0.0], [2.0, 0.1]]
fit = fit_modes(points, bandwidth=0.35)
print(basin_association(fit, [0, 0, 1, 1])["occupancy"])
density, gradient, hessian = gaussian_field(points, [[0.0, 0.05]], bandwidth=0.35)
```

The API uses NumPy. The analytic gradient and Hessian refer to the log-density. Fit seeds include every observation and a Cartesian lattice over the bounding rectangle. Each step moves to the current kernel-weighted mean of the observed locations. A reported maximum must converge within the bandwidth-relative step tolerance and have negative maximum Hessian eigenvalue beyond the recorded curvature tolerance. The output counts unaccepted and iteration-limited starts. Incomplete ascent from a sample has assignment −1. The reader displays observation counts, rather than integrated probability mass, in each basin. A sense match requires exactly two maxima, complete assignment and a strict majority of each sense in a different basin.

An independent implementation samples a density raster and uses BFGS to maximize log-density from regional highs and sample centers. It checks all terminal locations, reconstructs density and curvature using finite differences, and replays each observed assignment with scalar iteration. It also compares terminal peak counts after every matched omission. Rotating the chart and changing the seed lattice tests numerical repeatability. Neither multistart nor the finite grid certifies global enumeration. At a near merger, a mathematically flat maximum can fail the strict numerical definition. [Audit and discrepancies](../evidence/planar_audit.json) · [Independent algorithm](../scripts/planar_audit.py) · [Mean-shift derivation](https://doi.org/10.1109/TPAMI.2007.1057) · [Gaussian-mixture mode discovery](https://doi.org/10.1007/3-540-44935-3_44)
