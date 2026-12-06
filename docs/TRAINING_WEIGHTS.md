# How field strength changes grammar learning

For each of ten fresh initializations we trained seven small causal decoders. One learned by next-token likelihood. For each auxiliary coefficient (0.125, 0.5, 2), one received a classwise field discrepancy with correct labels and another received the same objective after shuffling labels within each minibatch. The ordinary arm is a shared within-seed baseline. Initialization, model architecture, examples, batch order, optimizer, update count, field targets and shuffle algorithm were matched. Increasing the coefficient required fitting a new model. [Design](../data/training_weights.toml) · [Fitting implementation](../src/semweft/weight_experiment.py)

## What changed

On the 128 fixed new frames, correct labels increased update-integrated full-vocabulary accuracy over shuffled labels by 1.62, 3.21 and 7.50 percentage points at the successive coefficients. Increasing the coefficient from 0.125 to 0.5 changed the label-specific gain by +1.59 points (95% seed-bootstrap interval −1.53 to +4.43). Increasing it from 0.5 to 2 changed it by +4.29 points (−1.48 to +10.63). Both Holm-adjusted exact sign references were 0.492. On the 64 legacy frames the corresponding label-specific gains were +6.19, −0.39 and +6.57 points. The ordered means on the new panel are compatible with sampling variation over seeds. The legacy series illustrates sensitivity to the evaluation frames. A population-level or optimal coefficient requires additional frame samples and coefficients. [Paired reductions](../evidence/weight_results.json) · [Explore every checkpoint](../atlas/generalization.html#training-weights)

The primary estimand subtracts shuffled accuracy from true-label accuracy within a seed and coefficient, integrates that contrast over updates by duration-weighted trapezoids, then subtracts the lower-coefficient integral from the adjacent higher one. Its units are absolute accuracy, displayed in percentage points. Individual prompts, minibatches, checkpoints and training arms are repeated measurements. The percentile bootstrap resamples complete seeds, holding grammar fixed. The exact two-sided sign reference flips a common sign per seed under sign symmetry. Holm correction covers the two adjacent comparisons on the new panel. The legacy contrasts, endpoint differences and both comparisons with ordinary training are descriptive. Training-field discrepancy in the figure always evaluates true-label class geometry even for the shuffled and ordinary fitted models. [Estimator](../src/semweft/weight_response.py) · [Independent rational-arithmetic audit](../scripts/weight_audit.py)

## Reproduce the training and analysis

Use the project science runtime for reductions and the pinned training interpreter for acquisition. The fitting runner creates one isolated, time-bounded worker per seed and preserves checkpoints outside the repository. Supply distinct, fresh absolute workspace paths for the two independent runs. The training workflow uses the macOS sandbox adopted by the preceding grammar-transfer experiment.

```sh
"$TRAIN_PYTHON" scripts/weight_run.py train --workspace "$FIRST" --training-python "$TRAIN_PYTHON"
"$TRAIN_PYTHON" scripts/weight_run.py train --workspace "$SECOND" --training-python "$TRAIN_PYTHON"
"$SCIENCE_PYTHON" scripts/weight_study.py --collect "$FIRST" "$SECOND"
"$SCIENCE_PYTHON" scripts/weight_study.py --check
```

The initial registered scoring implementation raised a PyTorch inference-tensor mutation exception during ordinary-arm scoring. Neither attempt advanced from that arm to a nonzero-weight fit. We retained both failed workspaces and the initial registration, bound the scoring routine to inference mode, and issued an amended registration before restarting in two fresh workspaces. Treatment assignment, training and estimands stayed fixed. The amended runs matched across all 350 saved weight files and 67,200 held-item decisions. Reloading checkpoints and evaluating the same prompts with independent padding/grouping reproduced all vocabulary winners. Each observation also retains the target logit minus the strongest other vocabulary logit in nats. [Initial registration](../evidence/weight_registration_initial.json) · [Amendment](../evidence/weight_registration.json) · [Failed-worker receipts](../evidence/weight_scoring_amendment.json) · [Acquisition receipt](../evidence/weight_receipt.json) · [Item arrays](../evidence/weight_items.npz)

## Reuse the numerical method

`semweft.weight_response.weight_response` takes ordered optimizer updates, seed identifiers, strictly increasing positive coefficients, ordinary correct counts (seed × update), true-label counts and shuffled-label counts (seed × coefficient × update), and the fixed panel denominator. Results include integer integrated numerators and denominators, endpoint effects, seed percentile intervals and exact sign references. Pair seeds across all arms before calling the function and apply a multiplicity correction for the registered family. The reduction requires NumPy. [Source and docstring](../src/semweft/weight_response.py) · [Executable example](../tests/test_weight_response.py)
