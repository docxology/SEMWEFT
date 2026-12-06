# How much does a matched fiber edit change token odds?

Open the [dose atlas](../editions/html/atlas/dose.html) and select *bat* in Qwen. Read the two panels at their respective sites. At the lexical anchor, the model has seen the ambiguous noun and its context but has yet to see the answer choices. At the answer cue, both choices and their order are visible. The first panel asks where anchor states concentrate. The second asks what happens to the final logits when a component of the cue state is changed.

## From a recipient to a dose curve

A recipient is one held-out prompt ending. Choose a different held-out clue as donor, keeping the format, label pair and order matched. One donor uses the recipient sense and the other uses the opposite sense. The edit moves along the component of each donor-minus-recipient direction perpendicular to the fitted cue chart. Both directions receive the smaller available length. A dose of zero retains the recipient. A dose of one applies the full matched displacement. The remaining decoder blocks and vocabulary readout produce both token scores. The score contrast uses intended minus alternative logit, in nats. A positive opposite-minus-same contrast means that the opposite donor raised this intended margin relative to its matched control. It can arise when both arms still prefer the same token. [Frozen design](../data/fiber_dose_design.json) · [Capture and replay](FIBER_DOSE_ACQUISITION.md)

Follow a single curve before averaging. The endpoint chord joins its measured contrasts at zero and full dose. A departure of either sign indicates that linear interpolation missed a measured value. The mean absolute departure records deviations that can cancel in the signed mean. The analytic slider is available at the terminal cut, where the readout consists of the original RMS normalizer and vocabulary head. At earlier cuts, the atlas reports the model evaluations at the registered doses. [Reduction, data axes and reuse](FIBER_DOSE_DATA.md) · [Numbered derivation](manuscript/08c_fiber_dose.md)

## What replicated on the fresh prompts?

At the reference width of 0.35 calibration SD, *bat* passed the terminal peak rule on the full panel and all nine joint format–clue omissions in each checkpoint. *Seal* failed on the full panel in both, and passed one of nine omissions in Qwen and four in SmolLM2. Both nouns had passed robustly in the earlier study. The new prompt wording, clues and token panel changed together. The experiment measures transfer across that combined change. Prefix deduplication prevents multiple choice endings from counting repeatedly toward the lexical density. [New outcomes](../evidence/fiber_dose_results.json) · [Earlier design and outcomes](SEAL_BAT_REPLICATION.md)

At full terminal dose the average opposite-minus-same intended margins were +0.184 nats for *seal* and −1.658 for *bat* in Qwen. They were +0.572 and −0.042 respectively in SmolLM2. Individual outcomes can differ from these averages. For deletion sensitivity remove the specified format and clue everywhere, including any use of that clue as donor. These are observed changes for the registered material in two fixed checkpoints. The two identical capture copies establish repeatability of the numerical acquisition. [Independent audit](../evidence/fiber_dose_audit.json) · [Terminal readout audit](../evidence/fiber_dose_terminal.json)

## Recompute with the archived observations

Run the following from the repository root with the locked science environment. The first command checks the estimator output, the second reconstructs the reductions independently, and the third evaluates the terminal readout coefficients against the saved logits. Raw-model recapture from local snapshot hashes and re-derivation of the coefficients have additional inputs detailed in the acquisition guide.

```sh
python scripts/fiber_dose_analyze.py --check
python scripts/fiber_dose_audit.py --check
python scripts/fiber_dose_terminal.py --check
```

## Which winner changes fall between sampled doses?

At the final cut a positive RMS scale divides both candidate logits. For these bias-free heads the winner is determined by the sign of an affine numerator. A same-sense and opposite-sense edit to the same recipient can therefore yield opposite winners over at most one subinterval. The reader reports each interval and whether the measured grid entered its strict interior or an included unit-domain endpoint. A tie at an internal root belongs to neither strict winner.

The analysis found 110 positive-length windows among 576 matched terminal paths. Nineteen contained no measured strict disagreement at the five registered doses. The grid detected another 26 only at the included full-dose endpoint. All 2,880 sampled comparisons of arm disagreement matched the original model outputs. Boundaries are exact for the archived binary coefficients before decimal display. They describe the terminal analytic readout on those measured donor directions. [Derived cases and bounds](../evidence/decision_windows.json) · [Proof and scope](manuscript/08g_decision_windows.md)

With the installed wheel, call `semweft.decision_windows.disagreement_window(same, opposite, doses)`. Each arm supplies two rows (intercept, slope) and two columns (token numerators) with a shared starting margin. The returned interval includes explicit endpoint inclusion flags when nonempty. To recompute all published paths run `python scripts/decision_windows.py --check`.
