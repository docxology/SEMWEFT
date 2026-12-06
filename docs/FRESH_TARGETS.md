# Two-word continuation replication

The independently frozen panel in `data/fresh_targets.json` tests *seal* (wildlife/document) and *spring* (season/hardware). Distinct calibration and test sets each contain four formats and four two-sense clues per word. Its 512 prompts per model cover both option orders. The lexical anchor precedes the option list. The same inference collector and statistical primitives as the six-word study capture every native cut, preserve the terminal residual before normalization and record the deployed logits of both continuations. The tests enforce distinct single-token answers, compositional tokenization of the full prompt plus each answer, disjoint within-word clue vocabulary, and balanced comparisons. A local registration binds the authored text, historical roster and immutable snapshot protocol before the four recorded acquisitions.

Using the pinned science interpreter and the local model snapshots described in [EXPERIMENTS.md](EXPERIMENTS.md), run the following for each of the four combinations of `MODEL=qwen|smol` and `REPEAT=a|b`. Set `SNAPSHOT` to that model's pinned snapshot directory and `SESSIONS` to a new task-owned parent outside this repository.

```sh
"$SCIENCE_PYTHON" scripts/fresh_targets_run.py --model "$MODEL" --snapshot "$SNAPSHOT" \
  --workspace "$SESSIONS/fresh_targets-$MODEL-$REPEAT" --science-python "$SCIENCE_PYTHON"
```

Recompute all published values from the compact archive and, if the retained raw runs are available, reproduce the archive from all four process outputs.

```sh
"$SCIENCE_PYTHON" scripts/fresh_targets_analyze.py --check
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "$SCIENCE_PYTHON" scripts/fresh_targets_analyze.py \
  --sessions "$SESSIONS" --check
```

The original acquisition and analysis are bound to study commit `0573bd19dbcf43d5971cf35da687dc41ce06a09c`. Run the compact check or raw replay from a full Git clone. The checker uses that commit to authenticate the original verifier and release metadata and requires matching scientific dependency specifications in the current checkout. The offline edition ZIP contains the paper and atlas. The clone supplies the Git objects for this check. [Original study record](https://github.com/docxology/SEMWEFT/blob/0573bd19dbcf43d5971cf35da687dc41ce06a09c/evidence/fresh_targets_manifest.json)

The raw session directories retain full anchor and cue tensors with regular-file hashes. The compact archive retains both final logits for every prompt and word-specific PC1 at every cut; the manifest supplies row order, token IDs, model/input/replay bindings and anchor invariance. The results distinguish new format only, new clue only, both new, and calibration. The preferred two-mode bandwidth, paired gap, complete crossed empirical resampling and eight deletion tests follow the original lexical protocol. The two new words contribute a separate out-of-panel replication. No donor swap was performed on these prompts.
