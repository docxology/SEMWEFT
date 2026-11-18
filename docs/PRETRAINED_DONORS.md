# Matched pretrained donor experiment

The dataset crosses six word contrasts, two senses, two option orders, four held-out families and four held-out paired clue indices. All 384 doubly held-out rows serve as recipients. Every other held-out clue supplies two donors, one of each sense, with the recipient's word, family and option order. The two directions of a sense swap and both option orders receive equal weight. Donor and receiver always use different clue blocks. Each donor is reused, so swaps and prompt pairs are dependent observations.

For each model and cut, the two leading raw cue-residual PCA directions for the word are estimated from calibration-family/calibration-clue prompts. The embedding, quarter, midpoint, three-quarter and terminal cuts are native residual states; nearest-block ties round upward. The experiment edits the final cue row and propagates the model's own remaining blocks and final vocabulary head. Its baseline comparison uses intact logits captured in the lexical experiment. [Lexical design](../data/lexical_design.json) · [Primary study protocol](../data/pretrained_donor.json)

## State and treatment definitions

An orthogonal chart projector P gives chart exchange r + P(d − r) and fiber exchange r + (I − P)(d − r) for receiver r and donor d. A whole-state swap sets r to d. A sham retains r. The seven primary-study conditions comprise same- and opposite-sense donors for each component and a single sham. A secondary comparison adds the two fiber directions at their shared shorter displacement length. With zero common length both treatments use the intact receiver. Relative dose discrepancy divides the length difference by the greater of one and the largest realized length.

The primary terminal contrast was fixed before any donor computation. In the brief interval between defining the secondary control and recording its registration, an initial primary-only SmolLM2 session had already launched. Its results were excluded and no effect had been inspected. Four fresh augmented sessions started after the addendum. The addendum's timing refers to those accepted augmented runs. No result from an earlier workspace is used for publication. [Secondary protocol](../data/pretrained_donor_dose.json) · [Registration chronology](../evidence/pretrained_donor_registration.json)

## Reproduce from the verified local captures

Use the locked science interpreter, original pretrained snapshots, and two successful independent lexical workspaces per model. Supply each session's corresponding raw lexical capture. The scripts run on macOS, with one CPU tensor thread per process, read-only inputs, network access denied and a 30-minute deadline. Change the model and snapshot for the second pair of executions.

```sh
python scripts/pretrained_donor_run.py --model qwen --snapshot "$QWEN_SNAPSHOT" \
  --baseline "$LEXICAL_ROOT/lexical-qwen-a/bulk/lexical" \
  --workspace "$DONOR_ROOT/donor-qwen-a" --science-python "$SCIENCE_PYTHON"
python scripts/pretrained_donor_run.py --model qwen --snapshot "$QWEN_SNAPSHOT" \
  --baseline "$LEXICAL_ROOT/lexical-qwen-b/bulk/lexical" \
  --workspace "$DONOR_ROOT/donor-qwen-b" --science-python "$SCIENCE_PYTHON"
python scripts/pretrained_donor_analyze.py --collect-root "$DONOR_ROOT" --out /path/to/new-output
python scripts/pretrained_donor_analyze.py --check
```

Each pair of accepted executions must agree byte for byte on the entire NPZ, hooks and dose audit. The collector verifies source stability, model weight hashes, equality of the calibration inputs across repeats and the identity of the corresponding published lexical capture. A reusable prefix-key/value cache supports independent cue edits. For the first registered receiver of each word, a full-sequence pre-hook independently patches every alternative donor, part and dose at each cut. Every identity edit is compared with its intact receiver. Every terminal whole-state patch is compared with the corresponding independently captured intact donor.

The compact observation array stores [receiver, cut, treatment slot, candidate token]. At each receiver and cut, the first 24 slots are three donor clue indices in ascending order, each with eight treatments: same/opposite fiber, same/opposite chart, same/opposite full state, then same/opposite equal-length fiber. Slot 24 is the single sham. The accompanying receiver and donor arrays hold integer indices into the immutable lexical prompt roster. Candidate order is semantic sense zero and one, independent of option order. The two target logits suffice to reconstruct every published paired margin and decision on this named pair.

Family deletion retains neither role in an omitted family. Clue deletion removes the clue as a receiver and a donor, then recomputes the contrast on the remaining crossed table. These ranges describe sensitivity to the actual sampled units. After inspecting the single-axis estimates, an exploratory crossed deletion also removed each family and clue together, maintaining both donor and receiver exclusions. Generalization to additional language models, lexical populations, or naturally occurring sense frequencies requires a different sampling design. A donor patch can combine a real donor's component with a recipient's context in ways outside the observed hidden-state distribution. [Compact summary](../evidence/pretrained_donor_results.json) · [Execution bindings](../evidence/pretrained_donor_manifest.json)
