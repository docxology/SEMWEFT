# Reproducing the SEMWEFT experiments

The largest local experiment uses 8,192 prompts per frozen checkpoint and a fully crossed display/readout design. Its guide includes exact scientific-runtime invocation, both replay workspaces and the reconstruction path from raw logits. [Eight-word protocol](FACTORIAL_STUDY.md)


The experiment driver runs on macOS with Python 3.12 and the system `/usr/bin/sandbox-exec`. The published Qwen measurements use CPU, float32, eager attention and one compute thread. Each run writes to an independent reproduction workspace. Its `bulk/evidence/` contains compact results to compare with the checkout's `evidence/`. Its `bulk/` also holds generated state arrays and training checkpoints. Receipt filenames are unique per invocation.

This guide covers the original synthetic, Qwen, training, code-edit and historical studies. The [study map](README.md#study-and-evidence-map) links to the subsequent two-decoder runs, matched donors and training cohorts.

## Provision the two environments

From the project root, use the two checked-in uv locks to prepare the software. Package provisioning can access the configured package index. The scientific computations run offline.

```sh
uv sync --locked --python 3.12 --project .
uv sync --locked --python 3.12 --project runtimes/training
```

The root lock supplies synthetic experiments and frozen Qwen inference (SciPy 1.17.1). The training lock reconstructs the environment used for the decoder and checkpoint verification (SciPy 1.15.3). Both pin PyTorch 2.8.0. The driver checks Python and the exact versions of every direct package before it starts. An existing admitted runtime can be selected with `--science-python /path/to/venv/bin/python` and `--training-python /path/to/other/venv/bin/python`. Use the virtual environment interpreter itself. The driver records the Python executable, project manifest and lock digests in an environment receipt and validates isolation for each selected runtime.

The Qwen-dependent commands read a previously acquired local snapshot of [Qwen3-0.6B at the study revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). The default is the standard Hugging Face cache, with support for `HF_HUB_CACHE`. To use a separate cache, pass `--snapshot /path/to/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`. The driver checks the SHA-256 hashes of the weights, model configuration, tokenizer and tokenizer configuration against the published field evidence. It grants the child read access to the snapshot and its individual cached blob targets.

The two-decoder extensions use the same Qwen revision and the original SmolLM2-135M base checkpoint at revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. Set `SCIENCE_PYTHON` and `TRAIN_PYTHON` to the absolute paths of the respective interpreter binaries, `QWEN_SNAPSHOT` and `SMOL_SNAPSHOT` to the corresponding revision-named snapshot directories, and `SESSION_ROOT` to a fresh external workspace. The snapshot protocol lists the required files and their SHA-256 values for both models. [Snapshot protocol](../data/causal_protocol.json) · [Two-model capture](MODEL_INTERVENTIONS.md#recompute-and-reproduce)

## Run the studies

Choose an output directory outside the repository. The driver holds an exclusive filesystem lock for this workspace, so independent executions can use separate directories. A repeated study in the same workspace replaces its generated result files. Use a fresh workspace to preserve both runs.

```sh
run_dir="$(mktemp -d "${TMPDIR:-/tmp}/semweft.XXXXXXXX")"
.venv/bin/python scripts/reproduce.py synthetic --workspace "$run_dir"
.venv/bin/python scripts/reproduce.py qwen --workspace "$run_dir"
.venv/bin/python scripts/reproduce.py history --workspace "$run_dir"
.venv/bin/python scripts/reproduce.py niche --workspace "$run_dir"
.venv/bin/python scripts/reproduce.py training --workspace "$run_dir"
.venv/bin/python scripts/reproduce.py verify-checkpoints --workspace "$run_dir"
```

One invocation of `.venv/bin/python scripts/reproduce.py all --workspace "$run_dir"` executes those six commands in order. Each study qualifies its runtime through the offline launcher. The launcher denies network access, process creation and writes to source, grants writes to explicit output and scratch directories, bounds study duration, and emits source-bound receipts in `$run_dir/receipts/`. The driver passes external output paths to each study. The profile also allows writes to the checkout's evidence directory for the lower-level publication workflow.

| Command | Inputs and outputs | Per-invocation deadline |
| --- | --- | --- |
| `synthetic` | Seeded peak-recovery, projection and trajectory experiments produce `synthetic_summary.json` and `synthetic_arrays.npz`. | 300 s |
| `qwen` | Whole-family held-out prompts produce `qwen_fields.json` and `qwen_states.npz`. Both token and terminal PCA charts fit training families. | 1,200 s |
| `history` | The bundled public case yields `history_trajectory.json` and `history_states.npz`. Revisions follow first-parent order among commits changing the selected path. | 1,200 s |
| `niche` | Twelve fixed coding fixtures produce `niche_pairs.json` and `niche_states.npz` for the applied, suppressed and independently reconstructed second-step observations. | 1,200 s |
| `training` | Five seeds crossed with four objectives produce 20 compact metric files and 100 weight checkpoints. The default training run schedules one seed and arm at a time. | 900 s per seed and arm |
| `verify-checkpoints` | Hash, size, metadata, common initialization and minibatch checks precede an exact recomputation of 200 train/test evaluations and `summary.json`. | 300 s |

To exercise the model loader with one prefix, run `.venv/bin/python scripts/reproduce.py qwen --smoke --workspace "$run_dir"`. For a short training example, run `.venv/bin/python scripts/reproduce.py training --arm field --seed 11 --steps 8 --workspace "$run_dir"`. Short curves are stored under `bulk/short-training-8/`. For a full 1,024-update run, available seeds are 11, 23, 37, 53 and 71, and arms are `ordinary`, `field`, `classifier` and `shuffled`. The training step controls the optimizer clock. Token position, the ordinal of a repository revision and the ordinal of a prospective edit are independent measurement clocks.

To verify retained checkpoints directly, supply `--checkpoints /path/to/training` to `verify-checkpoints`. That directory contains `ordinary-11/step-0000.pt` and the corresponding directories for the other arms and seeds. When this workspace contains a new training series the verifier uses its compact metrics. With a fresh workspace it stages the published measurements in `bulk/published-training-verification/` and compares the supplied weights against those. An incomplete local series produces an error that identifies the missing run. The published bulk tensors total 113,846,300 bytes across all model checkpoints.

## Reconstruct the historical case from Git

Ordinary `history` runs use the exact function strings, commit metadata and source-blob identifiers preserved in `data/history.json`. To reproduce that file and its license independently, point the optional preparation command at a complete local public checkout of `docxology/template` with the pinned objects already present.

```sh
.venv/bin/python scripts/reproduce.py prepare-history \
  --template-repo /path/to/local/public/template --workspace "$run_dir"
```

The extractor checks that revision `ad0157b9020b1b0df15087e3388f3f96e72ca88a` is an ancestor of pinned public head `f89c4cf959d42854e09dfb46c2fdf3340b4dcdfd`. It extracts `discover_projects` from `infrastructure/project/discovery.py` starting at `444e607ecd9eb6144c707c1c6d8d6acb322793f9`. Twelve path-changing commits yield seven distinct function strings. Preparation needs local Git subprocesses, so it uses a separate 240-second network-denied, scratch-write-only stage. It compares both regenerated files byte for byte against the published bundle before retaining them under `bulk/prepared-history/`.

Historical chart fitting uses the earliest revision's hidden states. Selection of the 29 common, nonoverlapping eight-token anchors uses their presence throughout the full retrospective sample. Their plotted paths can describe the evolution of this particular function. Any forecast would require anchor selection frozen before the forecast interval.

## Replay the projection and uncertainty audits

The projection sweep uses the centered cue-state Gram matrix, each state's inner product with the unembedding contrast, the intercept and squared contrast norm. These sufficient statistics fit in a small archive. Training rows define the eigensystem. The independently recorded terminal logits on the other rows define the residuals. The following commands reproduce the published sweep and compare all 12 field specifications and all endpoint contrasts with the retained evidence.

```sh
python scripts/readout_audit.py --check
python scripts/analyze_uncertainty.py --check
python scripts/readout_audit.py --check --states /path/to/bulk/qwen_states.npz
```

To change the family support threshold, bandwidths, dimensions, grid sizes, or training contrasts, copy `data/uncertainty.toml`, edit it and pass `--config study.toml --output results.json` to the uncertainty script. Each result binds its input hashes and effective configuration. [Uncertainty settings](../data/uncertainty.toml) · [Frozen results](../evidence/uncertainty.json)

## Use the generic analyzer on the Qwen capture

Export the original normalized vector and measured token contrast at every prefix. This retains whole prompt boundaries and the original training and held-out families. The export checks the capture against the study manifest. Supply a new output path with available disk space. The adapter sets an absolute readout-agreement tolerance of 0.000025 nats for the float32 prefix head and float64 decomposition.

```sh
export_dir="$(mktemp -d "${TMPDIR:-/tmp}/semweft.XXXXXXXX")"
python scripts/export_qwen_trajectories.py --states /path/to/bulk/qwen_states.npz --output "$export_dir/qwen-prefixes.json"
semweft example "$export_dir/profile"
semweft analyze "$export_dir/qwen-prefixes.json" --config "$export_dir/profile/analysis.toml" --output "$export_dir/qwen-fields.json"
semweft plot "$export_dir/qwen-fields.json" --output "$export_dir/qwen-fields.png"
```

This profile fits its display to all training prefixes and weights each trajectory equally. The original paper's semantic plate projects prefixes into an anchored *bank*-token frame and gives each visit equal weight. The two analyses answer different sampling questions. The offline explorer retains the paper's anchored frame. [Analysis contract](ANALYSIS.md)

The bundled profile was also run end to end on the recorded 831 prefix states. Its held-out field contains 428 states, 412 within-prompt transitions and 1,587 supported cells out of 3,721. All held-out observations fit inside its plotting domain. The training-prefix PCA prediction of the held-out prefix contrasts has $R^2=-0.0394$. The maximum absolute reconstruction discrepancy after adding back the fiber is 0.00002255 nats. Reproduce this independent check with `python scripts/export_qwen_trajectories.py --states /path/to/bulk/qwen_states.npz --check-profile`. [Prefix reference measurements](../evidence/prefix_profile.json)
