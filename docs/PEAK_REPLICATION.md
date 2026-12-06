# Cross-model replication of contextual peaks

Six ambiguous anchors appeared in 12 new prompt formats. Each format crossed two distinct situation clauses for each of two senses of every anchor. Six balanced prose/structured formats supplied a training chart. Six different formats supplied a held-out sample with new situation clauses. Formats reuse clauses within a split, so the design tests a fixed set of scenarios across presentation formats. The two locally executed frozen decoders saw the same 288 text strings. All six literal anchors and all continuation options extended their respective tokenizers by one token. Choice order was counterbalanced and the lexical anchor always preceded the continuation menu. [Frozen design](../data/cross_design.json) · [Capture identities](../evidence/cross_capture.json)

## Registered primary comparison

At each native residual cut, we evaluated the model's own final RMS normalization at the lexical anchor and fitted a separate first principal component to training states for each contrast. Coordinates from different models have independent bases. We compare within-model mode counts, association and robustness at specified depths. At the embedding both senses of a given anchor share one vector, making its density in training standard deviations undefined. We preserved these ineligible cases as such.

The primary bandwidth was 0.35 training standard deviations with the previously published kernel and matching rule. Gaussian densities were sampled from −5 through +5 training SD at 401 grid points. An interior maximum needed prominence of 6% of the peak density. The sense medians needed separation of at least 0.5 training SD. Exactly two modes had to fall within 0.65 training SD of the two ordered medians. The primary criterion required this on the complete held-out sample and after every whole-family deletion in both models. The former study supplied an observed historical baseline for *bank, bat, crane,* and *pitch*. The new *bass* and *mouse* contrasts tested extension. The observations compare empirical KDEs at prespecified smoothing scales. [Original Qwen study](DEPTH.md) · [Silverman on KDE bandwidth and multimodality](https://doi.org/10.1111/j.2517-6161.1981.tb01155.x)

For each terminal contrast, an exact whole-family empirical bootstrap sampled six of the six held-out families with replacement. Across models the draw identities were paired. The 462 distinct multisets were weighted by the number of their ordered draws, yielding 46,656 assignments. Each draw re-estimated the test density and sense medians with the training chart fixed. A separate negative control exchanged sense identities within entire families using the same exchanges for both models. The 64 assignments included both the observed labels and a complete reversal. The empirical frequency of a jointly successful match summarizes this particular decision rule on these six families. [Efron on bootstrap resampling](https://doi.org/10.1214/aos/1176344552)

## Results and interpretation

| Anchor | Comparison | Joint family bootstrap matches | Terminal mode counts at 0.70 SD, Qwen / SmolLM2 |
|---|---|---:|---:|
| bank | Repetition | 46,656 / 46,656 | 2 / 2 |
| bat | Repetition | 41,710 / 46,656 | 1 / 2 |
| crane | Repetition | 46,656 / 46,656 | 2 / 2 |
| pitch | Repetition | 46,656 / 46,656 | 2 / 1 |
| bass | Extension | 46,403 / 46,656 | 2 / 1 |
| mouse | Extension | 46,656 / 46,656 | 2 / 2 |

Every terminal contrast satisfied the primary criterion in both models, including all 72 single-family deletions. At 1.10 training SD every terminal density had a single detected peak. The intermediate bandwidth in the table exposes model-specific sensitivity hidden by agreement at the primary and widest settings. On *bat*, 4,946 paired bootstrap draws failed the joint association rule despite success after every single deletion. These results condition on a fixed training chart and held-out cue vocabulary. [All empirical cells and endpoint checks](../evidence/cross_peaks.json)

The registered label control retained the two-median match under 44 of 64 family relabelings for every contrast. Exchanging all labels leaves the unordered-median rule invariant. A majority of similarly ordered families can preserve both median locations even when other families' labels have been exchanged. The rule is sensitive to modal geometry and provides limited evidence about the direction of semantic ordering by itself.

In an explicitly exploratory check, we oriented PC1 using the sign of the difference between the two training-sense means. Within each matched held-out family and wording we then compared its two sense coordinates, counting a tie as one half. All 12 matched pairs retained the training ordering for each anchor and model, with mean sense separation ranging from 1.29 to 2.25 training SD. All six family means were positive in each comparison, giving an unadjusted two-sided sign reference of 2/64; these 12 comparisons share the templates and precede any multiplicity adjustment. Repeating the density check separately for each wording preserved both peaks after every deletion in 22 of 24 model–anchor–wording combinations. The exceptions were the first wording of Qwen *bat* and SmolLM2 *bass*. This analysis separates lexical ordering, modal shape and stability across the sampled wordings. The six families share two held-out scenario clauses per sense, which limits inference about unseen lexical contexts.

## Reproduction

The compact replay needs the pinned scientific environment. It checks the source, design, archived PC1 coordinates and historical peak study before recomputing every unrounded endpoint and all 1,440 native model/contrast/depth/bandwidth cells, including 48 constant-embedding cells. The JSON includes each named family deletion and a terminal KDE grid for each model, word and bandwidth.

```sh
python scripts/cross_peaks.py --check
```

The primary raw capture and its per-model independent replay are part of the intervention workflow. A third, independent Qwen reader collects the lexical residual by processing each complete prompt and observing the output of every decoder block. It also evaluates the full vocabulary head on the last token. At float32 precision every one of its 8,552,448 lexical activation values and all 576 selected full-head logits exactly matched the primary capture. The raw arrays and original execution receipts are kept outside Git. [Model interventions and capture commands](MODEL_INTERVENTIONS.md)

```sh
python scripts/cross_qwen.py --science-python /path/to/locked/science/bin/python \
  --workspace /path/to/independent-qwen
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python scripts/cross_peaks.py \
  --qwen /path/to/causal-qwen-a --smol /path/to/causal-smol-a \
  --reference /path/to/independent-qwen --check
```

To collect independent evidence into a new destination, replace `--check` with `--evidence /path/to/new-evidence`. Working source and the previous study are read from the checkout. The collector binds raw states, prompts, token IDs, receipts and compact coordinates. A new execution receipt can identify a distinct run with byte-identical scientific payloads. [Archived PC1 coordinates](../evidence/cross_coordinates.npz) · [Crossed corpus generator](../src/semweft/depth_design.py) · [Composable peak and stability methods](../src/semweft/cross_peaks.py)
