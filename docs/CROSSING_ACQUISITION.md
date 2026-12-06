# Acquiring and replaying the crossed material study

## Where each observation comes from

The two earlier instruments disagreed about terminal peak support for *seal*. They changed prompt framing and contextual clues at the same time. The crossing reuses text from both instruments, combines each source of framing with each source of clues, and holds the final question scaffold fixed. The earlier source is the seal–bat replication; the later is the graduated fiber study. To give the origins equal weight, take the first three available formats and paired clues in source order in each training or held split. The complete ordered texts, source indices and token panels are in the design. The SHA-256 digest in the registration commits to the ordered UTF-8 prompts, with a null byte after each prompt. [Frozen materials](../data/crossing_design.json) · [Estimands](../data/crossing_estimands.json) · [Local pre-execution registration](../evidence/crossing_registration.json)

A lexical observation ends at the native token for the noun. A prompt ending varies the displayed answer vocabulary and order while keeping that prefix fixed. There are 576 distinct prefixes across both words and all splits, each with eight endings. Each of the 4,608 complete texts per checkpoint yields all eight scored vocabulary logits. Of these texts 1,152 belong to the double holdout. The smaller effective geometry unit is the distinct pre-option prefix; one origin crossing has 18 held prefixes per word. The tokenization check verifies the appended identity of every scored token against both tokenizers even when that pair is absent from the displayed options.

Calibration uses the full crossing of calibration formats and clues, pooling origins. Each word and native depth gets its own axis from identically normalized anchor states. The same fitted axis serves every held origin crossing. The terminal intervention uses a separate cue plane in unnormalized residual coordinates. It pairs each receiver with both alternative clues from its own clue origin. Format, displayed pair and option order remain fixed. After projecting off the cue plane, each donor arm receives the shorter available displacement length. We retain both raw token scores for every scored pair after either arm, together with the realized displacement norm. The full native forward with a replacement hook supplies independent control panels. The compact arrays are indexed in canonical sense order, including when the displayed options are reversed. [Scientific capture implementation](../src/semweft/crossing_capture.py) · [Array shapes, axes and controls](../evidence/crossing_manifest.json)

## Locate a real prompt and recover its measurements

The package provides the prompt constructor. Here the first held format in each origin uses indices 6 and 9 and the first held clue from the later origin uses index 9. The same row can be found in the installed offline atlas. This example prints the displayed pair, an off-display pair, and the corresponding two edited logits for each donor arm.

```python
from pathlib import Path
import json
import numpy as np
from semweft.fiber_dose_design import prompt

root = Path.cwd()
design = json.loads((root / "data/crossing_design.json").read_text())
word, sense, shown, order, scored = 0, 0, 0, 1, 2
fmt, clue = 6, 9
print(prompt(design, word, fmt, clue, sense, shown, order))
with np.load(root / "evidence/crossing_qwen.npz", allow_pickle=False) as a:
    idx = word, fmt, clue, sense, shown, order
    print("Displayed target logits", a["all_logits"][idx][shown])
    print("Off-display target logits", a["all_logits"][idx][scored])
    fi = design["held_formats"].index(list(design["formats"])[fmt])
    ci = design["held_clues"].index(clue)
    print("Donor clue indices", a["donor_clues"][ci])
    print("First donor slot, same and opposite arms",
          a["terminal_logits"][word, fi, ci, sense, shown, order, 0, :, scored])
```

## Verify the compact measurements

In the locked research environment these commands check the archived measurements, source digests, donor roster, paired edit lengths, independently repeated capture bytes and coverage of the raw-state audit.

```sh
python scripts/crossing_io.py --check
python scripts/crossing_raw_audit.py --check
```

## Repeat the native forwards and independent raw-state audit

Start from the v0.12.0 source. Provision the declared macOS environment and local weight snapshots, then assign their absolute paths to `SCIENCE_PYTHON`, `QWEN_SNAPSHOT`, and `SMOL_SNAPSHOT`. Each workspace must be fresh. It retains the raw anchor states at each layer and the raw pre-normalization terminal cue for every ending. The project runner verifies the registered dependencies and weights, denies network and source writes, limits elapsed execution, and records both environment and source digests. The collector checks each duplicate acquisition byte-for-byte and retains its original published manifest on replay. [Environment setup](EXPERIMENTS.md) · [Snapshot pins](../data/causal_protocol.json) · [Qualified runner](../scripts/crossing_run.py)

```sh
CROSSING_SESSIONS="$(mktemp -d)"
for repeat in a b; do
    "$SCIENCE_PYTHON" scripts/crossing_run.py --model qwen --snapshot "$QWEN_SNAPSHOT" \
      --workspace "$CROSSING_SESSIONS/crossing-qwen-$repeat" --science-python "$SCIENCE_PYTHON"
    "$SCIENCE_PYTHON" scripts/crossing_run.py --model smol --snapshot "$SMOL_SNAPSHOT" \
      --workspace "$CROSSING_SESSIONS/crossing-smol-$repeat" --science-python "$SCIENCE_PYTHON"
done
"$SCIENCE_PYTHON" scripts/crossing_io.py --sessions "$CROSSING_SESSIONS"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$SCIENCE_PYTHON" scripts/crossing_raw_audit.py --sessions "$CROSSING_SESSIONS" \
  --qwen "$QWEN_SNAPSHOT" --smol "$SMOL_SNAPSHOT"
```

The independent audit uses the raw residuals, selected checkpoint vocabulary rows and final RMS gain. It reconstructs the common lexical axis and cue plane from sample Gram eigensystems, then reconstructs all intact and edited logits in float64 and compares them against the native observations. The maximum absolute discrepancies, array coverage and exact input hashes are in the audit record. Computational repeats use the same models and material. The finite origin and omission comparisons quantify sensitivity to the specified text. [Raw-state audit](../evidence/crossing_raw_audit.json) · [Independent implementation](../scripts/crossing_raw_audit.py)
