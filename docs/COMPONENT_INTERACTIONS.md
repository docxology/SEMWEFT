# Natural chart and fiber interventions

A donor changes a recipient residual by a vector $d$. SEMWEFT fits a lexical chart on independent calibration formats and clues, then uses its orthogonal projector $P$ to split that observed displacement into chart and fiber components. The recipient, recipient plus $Pd$, recipient plus $(I-P)d$, and complete donor state answer a within-donor question. How does changing one component affect the readout when the other component is absent or present?

## Experiment

The study crossed the nouns *seal* and *bat* with eight formats, eight paired clues, two senses, two token pairs and both presentation orders. Four formats and four clues define calibration. Four different formats and four different clues define the jointly held panel. These include a postscript and a catalog correction. Held bat clues describe a nectar hunter above a banana grove and a coach checking a junior slugger's wooden barrel. Each decoder read 1,024 prompt endings. Each word uses two single-token contrasts, *pup/crown* and *ocean/decree* for seal, and *wing/glove* and *insect/stadium* for bat. The registration binds the exact text, tokenization checks, checkpoint revisions, model hashes, protocol and capture sources. [Design](../data/component_design.json) · [Registration](../evidence/component_registration.json)

At each of four native decoder cuts, every held recipient was coupled to the three remaining held clue pairs in the same format. The same-sense and opposite-sense donor versions shared a clue-pair index, token pair and display order. Only the final prompt-token residual changed. Earlier tokens retained recipient states. The continuation through the remaining decoder blocks returned the two target logits. Terminal donor recovery, sham replays, chart leakage, Pythagorean closure and independent model forwards test the intervention implementation. Natural component lengths vary with the donor. The separate matched-length study addresses intervention magnitude under a different construction. [Capture](../src/semweft/component_capture.py) · [Controls and compact-array axes](../scripts/component_io.py) · [Earlier transfer study](../docs/TRANSFER_EXPERIMENT.md)

## Reading a result

For each recipient and donor, take the intended minus alternative token logit in the four states, denoted $R,C,F,W$. The interaction is $W-C-F+R$. The two order-averaged contributions are half the sum of the two chart increments and half the sum of the two fiber increments. Together they reconstruct $W-R$. Subtract the same-sense result from its paired opposite-sense result and average across the finite held panel. A signed average can cancel even when individual edits have sizable interactions. The report includes absolute interactions within each donor sense and identity-preserving omission ranges, computed by removing a clue from both donor and recipient roles. These ranges describe design sensitivity. They carry no population coverage guarantee. [Statistics](../src/semweft/component_interactions.py) · [Case and panel audit](../evidence/component_audit.json)

All four terminal word–checkpoint panels passed the prespecified lexical peak rule at the primary width, including every single and joint format/clue omission. Output effects depended on both model and word. At the Qwen bat terminal cut, opposite donors reduced the intended margin by 1.159 nats relative to same-sense donors. The order-averaged fiber allocation was −1.219 and the chart allocation was +0.061. At the SmolLM2 seal terminal cut, a +1.592 fiber allocation opposed a −1.253 chart allocation, summing to the +0.339 whole-donor contrast. An allocation divides the measured effect of a raw-cue edit between its two components. It is a different quantity from the additive score residual of an intact normalized state. These are effects on the selected continuations in fixed pretrained models. The peak rule examines lexical residuals across native depth, while the intervention score examines final cue-conditioned logits. [Complete results](../evidence/component_results.json) · [Interactive atlas](../atlas/components.html)

## Reproduce and audit

The checked-in compact arrays preserve every selected pair of raw token logits, actual displacement lengths, lexical chart scores and terminal RMS denominators for the four states. The registration precedes all four acquisitions. Each model was loaded afresh twice in separate qualified no-network workspaces. Both repetitions reproduced their respective raw and compact files byte for byte. Scientific evidence is listed in the [acquisition manifest](../evidence/component_manifest.json).

From the repository root, use the locked science interpreter. The following checks consume the compact package without model weights.

```sh
python scripts/component_io.py --check
python scripts/component_analyze.py --check
python scripts/component_audit.py --check
python scripts/component_raw_audit.py --check
python -m pytest -q tests/test_component_interactions.py
```

For a model replay, point `SCIENCE_PYTHON` at the qualified science environment, `QWEN_SNAPSHOT` and `SMOL_SNAPSHOT` at the revision-named local model directories in the [checkpoint protocol](../data/causal_protocol.json), and `SESSION_ROOT` at a fresh writable directory outside the repository. Repeat labels identify independent processes.

```sh
for model in qwen smol; do
  case "$model" in qwen) snapshot="$QWEN_SNAPSHOT" ;; smol) snapshot="$SMOL_SNAPSHOT" ;; esac
  for repeat in a b; do
    python scripts/component_run.py --model "$model" --snapshot "$snapshot" \
      --science-python "$SCIENCE_PYTHON" --workspace "$SESSION_ROOT/component-$model-$repeat"
  done
done
python scripts/component_io.py --sessions "$SESSION_ROOT"
python scripts/component_raw_audit.py --sessions "$SESSION_ROOT" \
  --qwen "$QWEN_SNAPSHOT" --smol "$SMOL_SNAPSHOT"
```

The independent raw audit reconstructs calibration axes, intact scores, edit lengths, terminal readouts and their normalization denominators directly from retained raw states and snapshot weights. Earlier-cut nonlinear continuations have separate sham, independent-forward and repeat controls. [Raw-state audit](../evidence/component_raw_audit.json) · [Audit implementation](../scripts/component_raw_audit.py)
