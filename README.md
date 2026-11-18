# SEMWEFT

**Semantic Embedding Maps With Explicit Fiber Terms**

SEMWEFT is a private research package and methods paper about what a one- or two-dimensional map can recover from a language model. It measures where hidden states occur, the next-token preference at each location, and the direction in which the states travel. For a named pair of continuations, the decoder log-odds split into an intercept, a displayed contribution, and a hidden-fiber contribution. The experiment checks their sum against the actual logits.

[Explore layers, peaks and training seeds](editions/html/atlas/depth.html) · [Explore individual prefixes](editions/html/atlas/index.html) · [Read the PDF](editions/SEMWEFT.pdf) · [Open the HTML edition](editions/html/index.html) · [Download the editable Word edition](editions/SEMWEFT.docx)

## Fresh experiments in 0.3.0

The frozen Qwen3-0.6B experiment crossed 16 authored families with four contrast pairs for *bank*, *bat*, *crane* and *pitch*, two senses and two wording variants. Eight complete families trained the display and eight evaluated it. Two independent offline runs agreed byte for byte on all 256 captured paths. Each path contains every prefix at the embedding and after all 28 transformer blocks.

| Question | Fresh observation |
|---|---|
| When do both peaks survive? | At the final layer and reference bandwidth of 0.35 training SD, all four anchor maps had two sense-associated peaks after each of eight single-family deletions. At 1.10 SD all four had one detected peak. |
| When does the fiber change a decision? | At the terminal cue the full vocabulary head preferred the expected token in 119/128 cases. The two-coordinate estimate was correct in 122/128. Restoring the fiber corrected four decisions and overturned seven. Below the final block the same readout acts as a fixed diagnostic lens. |
| Does training the map improve prediction? | Seven fresh seeds produced 28 trained decoders and 140 reloaded checkpoints. The trained field fit better than both ordinary and shuffled controls in every new seed. Held-out accuracy differences averaged +4.91 and +3.35 percentage points, respectively, with both paired intervals spanning zero. |
| What happens inside those trained decoders? | At the final checkpoint of the field-trained models, mean geometric discrepancy fell from 1.045 at the embedding to 0.354 at the final block. At that final block, dropping the fiber reversed 40.4% of the held-out pair preferences. |

![Qwen depth profiles for four named token contrasts.](output/figures/layer_fibers.png)

The study guides identify the experimental units, lens definitions, predeclared outcomes, replay commands and bulk storage requirements. Mathematical statements, tables and equations are numbered by the template. Measured manuscript values are injected from the records during each build. [Qwen depth experiment](docs/DEPTH.md) · [Seed replication](docs/SEED_REPLICATION.md) · [Rendering and variable bindings](docs/MANUSCRIPT.md) · [0.3.0 verification record](evidence/depth_validation.json)

## What was measured

| Experiment | Unit of observation | Result |
|---|---|---|
| Peak recovery | Independent draws from known multimodal populations | At 6% rare mass, five standard deviations of separation, and 256 draws, both modes survived in 24/32 samples with bandwidth 0.5 and 0/32 with bandwidth 1.35. The equal-mass population threshold is derived analytically. |
| Frozen decoder | Held-out matched prose and code contexts for *bank* | The two-dimensional target-token chart classified 16/16 senses. At the later cue, Qwen preferred the expected one of two continuation tokens in 9/16 cases. Their combined probability averaged 0.0010 across those contexts. |
| Learning through time | Four objectives × five matched seeds × five saved checkpoints | Aligned field matching reduced held-out squared MMD to 0.464 from 1.125 under ordinary training. Its accuracy difference against shuffled targets was +2.5 percentage points, with a paired 95% seed-bootstrap interval of −11.9 to +12.2 points. |
| Codebase feedback | Twelve two-decision paired fixtures | Applying the first model-selected edit changed one next greedy action. Two apply cases and three no-op cases passed the final task contract. |
| Historical code | Twelve first-parent integration events, seven function texts, 29 matched token spans | Across the May 28 change to project discovery, the terminal hidden state moved 41.17 units. Its two-dimensional projected displacement was 3.68. The invariant prefix had zero measured movement. |

The eleven figure plates have separate color scales for density and signed intensity, tracked source manifests, units, captions, and text alternatives. The manuscript supplies numbered definitions, propositions, equations, and an ontology table generated from a single registry. [Figure registry](output/figures/figure_registry.json) · [Notation registry](data/notation.json)

## What changes when you change the chart?

At the terminal cue, the first two training principal components explain 34.79% of training variance and retain a held-out decoder $R^2$ of 0.773. The single axis aligned with the frozen *finance* minus *geography* readout explains just 0.60% of training variance and recovers that token contrast to a held-out RMSE of 0.00000064 nats. The 15-component sweep and its compact inner products can be replayed without downloading the decoder. [Projection audit](evidence/readout_audit.json) · [Mathematical derivation](manuscript/06b_readout.md)

At the reference two-dimensional bandwidth, 13.0% of grid cells pass the prefix, family and density support thresholds. Those cells contain 89.5% of the mass inside the plotting window. The interactive atlas lets readers follow a token, change bandwidth, compare cohorts and examine the hidden-fiber contribution. The sensitivity study reports how field coverage and the paired endpoints vary with the sampling unit. [Uncertainty study](manuscript/06a_uncertainty.md)

## Use the package

The 0.3.0 wheel analyzes your own ordered hidden states and scalar contrasts in Python 3.12. The analysis command requires NumPy. The plot extra adds Matplotlib. Start with a bundled example, then substitute your trajectories or edit its TOML profile.

```sh
python -m pip install './distribution/semweft-0.3.0-py3-none-any.whl[plot]'
semweft example demo
semweft analyze demo/trajectories.json --config demo/analysis.toml --output demo/fields.json
semweft plot demo/fields.json --output demo/fields.png
```

The profile sets the chart, dimension, bandwidth, sampling weights, support thresholds and grid. A supplied affine decoder enables exact chart/fiber accounting. Include timestamps for irregular observations. APIs expose the chart, projected trajectories, field estimator and readout sweep independently for use in other pipelines. [Analysis guide](docs/ANALYSIS.md) · [Installable wheel](distribution/semweft-0.3.0-py3-none-any.whl)


From a full checkout, the supported scientific environment uses Python 3.12 and the checked-in lock. The reconstruction driver also accepts existing qualified environments.

```sh
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
uv run --locked python scripts/verify_evidence.py
```

The numerical modules can also be imported directly.

```python
import numpy as np
from semweft.fields import density_1d

grid = np.linspace(-4, 4, 201)
curve = density_1d(grid, np.array([-1.1, -1.0, 1.0, 1.1]), bandwidth=0.4)
```

The frozen-model studies use the original Qwen3-0.6B checkpoint at `c1899de289a04d12100db370d81485cdf75e47ca`. The paper uses post-normalization hidden states and single-token log-odds measured with an unmodified decoder. The training study uses a separate, two-layer, 128-wide model and four supervised senses. Full regeneration instructions cover historical source preparation, the two locked runtimes, individual studies, and checkpoint verification. [Experiment guide](docs/EXPERIMENTS.md) · [Pinned Qwen weights](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

## Locate the work

| Location | Contents |
|---|---|
| `src/semweft/` | Kernel fields, modes, geometric controls, frozen inference, training interventions, code experiments, and plots |
| `evidence/` | Compact measurements, study manifests, per-seed checkpoint identifiers, and aggregate uncertainties |
| `manuscript/` | Modular paper, bibliography, renderer configuration, and generated figure sections |
| `editions/` | PDF, Word, and navigable HTML |
| `data/` | Ontology, fixed public case history, and its upstream license |

The private repository contains source, compact evidence, and the editions. Model weights, raw activation arrays, and training checkpoint binaries are held outside Git. The historical case preserves source from the Apache-2.0-licensed public template project. [Source and license](data/history.LICENSE)

## Rebuild the paper

The manuscript renderer is pinned to public `docxology/template` commit `f89c4cf959d42854e09dfb46c2fdf3340b4dcdfd`. Provide an isolated checkout at that commit, its prepared Python runtime, Pandoc, pandoc-crossref, and TeX. The script connects the private project to the isolated renderer, regenerates figures from compact data, builds the three editions, and verifies them before replacing a previous build. The portable HTML includes its figures, fonts, navigation, and native mathematical markup.

```sh
.venv/bin/python scripts/render.py \
  --template /path/to/isolated/template \
  --template-python /path/to/template/.venv/bin/python \
  --science-python .venv/bin/python
```

For independent full evidence verification, supply the external training and inference arrays, the public Git history, and the pinned weight directory using the verifier's `--bulk`, `--template`, and `--snapshot` options. The initial scientific source revision is kept in this repository's Git history. Two historical provenance files retain the original source-path spelling used when the experiments were first run.

The release wheels include the historical function corpus and its license. The original 0.1.0 reproduction matched all 100 checkpoint hashes and the 26 original result files. [Independent reproduction record](evidence/renamed_reproduction.json) · [Edition checksums](editions/SHA256SUMS) · [Historical 0.2.0 verification record](https://github.com/docxology/SEMWEFT/blob/3a356be5709d45431cb959ae25d8fc9923e956f6/evidence/methods_validation.json)
