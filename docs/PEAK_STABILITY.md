# Which prompt groups support two peaks?

Seven of eight words show two sense-matched peaks at the final cut in both checkpoints at bandwidth 0.35. Each of those seven still passes after removing any one held-out format, any one paired clue, or one of each together. At wider bandwidths a joint deletion can expose a dependence that both separate checks miss. This guide explains how to identify the specific contexts responsible for a change in the detection result. [Interactive atlas](../atlas/generalization.html) · [Manuscript figure](../output/figures/peak_stability.png) · [Methods and equation](manuscript/07h_peak_stability.md)

## Samples, coordinates and decisions

The original study supplies six words and the fresh-target study supplies two. Each word has two senses, four held-out formats and four held-out clue pairs. A clue ID identifies two sense-specific cues. For each checkpoint and word we read the anchor coordinate at all native cuts, from embedding to the final block. The anchor precedes the answer options. Keeping each prompt in its first option order counts a shared anchor once. The evaluation condition holds out both the format and the clue from calibration. [Original lexical design](LEXICAL_GENERALIZATION.md) · [Fresh-target design](FRESH_TARGETS.md)

| Evaluated sample | Number of decisions per cut and bandwidth | Format × clue pairs retained | Anchor observations retained |
|---|---:|---:|---:|
| Full set | 1 | 4 × 4 = 16 | 32 |
| Remove one entire format | 4 | 3 × 4 = 12 | 24 |
| Remove one entire clue pair | 4 | 4 × 3 = 12 | 24 |
| Remove a format and a clue pair together | 16 | 3 × 3 = 9 | 18 |

Removing a format and a clue removes every observation belonging to **either** group. For example, deleting the *postcard* format and clue 6 also removes *postcard* prompts constructed with the other three clues, and clue 6 prompts in the other three formats. Both senses stay represented in every retained crossing.

1. Fit the anchor chart on calibration observations for the selected checkpoint, word and native cut. Freeze its first principal direction. Subtract the calibration mean and divide by its population standard deviation. When that scale is indistinguishable from zero at floating-point precision, every decision at that cut is undefined.
2. On the retained observations, estimate a Gaussian kernel density on 401 grid nodes spanning −5 to +5 calibration standard deviations. Evaluate the four prespecified bandwidths 0.18, 0.35, 0.70 and 1.10 in the same units. Hold the grid, centering and scale fixed as observations leave the sample.
3. Find local density maxima with prominence at least 6% of the retained density's maximum. The rule passes when exactly two qualify, the two sense medians are at least 0.50 standard deviations apart and each sorted peak lies within 0.65 standard deviations of the corresponding sorted median. Recompute both medians and the prominence threshold for each retained set. The sort makes this assignment invariant to reversal of the chart axis. [Peak rule](../src/semweft/depth_statistics.py) · [Deletion algorithm](../src/semweft/peak_stability.py)

## Read the layers and the terminal heatmaps

The publication figure prints the number of passing joint deletions in each terminal word–width cell. A multiplication sign marks a full sample that failed. The layer panels assign each word to the first stage it fails at the reference bandwidth, starting with the full set, proceeding to the single deletions and finishing with the joint deletions. Hatching denotes undefined calibration. The two checkpoints have different numbers of cuts. A numbered cut identifies a position within its own checkpoint.

Across the four bandwidths, 64 of 1,920 word–checkpoint–cut–bandwidth combinations have undefined scale. In the other 1,856 combinations, 781 fail on the full set, 93 pass on the full set and lose a match after at least one single deletion, and 98 pass all single deletions and lose a match after at least one joint deletion. The remaining 884 pass every check. Nearby layers and related widths reuse observations. These counts describe coverage of the enumerated design. [Machine-readable evidence](../evidence/peak_stability.json)

- **SmolLM2, seal, final cut, width 0.70.** The full sample and all eight single deletions pass. Fifteen of sixteen joint deletions pass. Only the combination of *postcard* and clue 6 loses the match. The flag identifies sensitivity to removing this union of prompts. Several observations changed together, so the result alone cannot identify a causal token or distinguish the effect of the smaller sample from its composition.
- **Qwen, bat, final cut, width 0.35.** The full sample fails. Two of four format deletions, three of four clue deletions and eight of sixteen joint deletions produce a match. A high joint pass count can therefore accompany failure on the complete sample. Always read the full-sample flag alongside the deletion count.

To find the *seal* exception in the [interactive atlas](../atlas/generalization.html), select **Fresh target pairs**, **seal** and **Both new**. In the SmolLM2 depth grid choose the rightmost cell at bandwidth **0.70**, cut **30/30**. Under **Peak stability under deletion**, the **postcard** row and **Clue 6** column read **No**. The top left cell and the two margins read **Yes**. Expand **Read the omitted formats and paired clues** to inspect the prompt text. **Download deletion outcomes** exports both checkpoints, every cut and all four widths for the selected word.

For each displayed combination, the joint fraction divides the count of passing joint deletions by sixteen. Its denominator enumerates the possible deletions from this specific crossing. The retained sets overlap, which precludes treating these decisions as independent Bernoulli trials. Extending the inference to new prompt populations requires specifying how future contexts are drawn. The decoder interventions have their own outcome, a change in final token logits. [Donor interventions](PRETRAINED_DONORS.md) · [Mode trees across perturbed samples](https://doi.org/10.1080/10618600.1998.10474773) · [Crossed sampling factors](https://doi.org/10.1214/07-AOAS122)

## Reproduce a named deletion

From the project root, rebuild the decisions in memory and compare them byte for byte with the checked-in evidence. The command uses the existing projected observations and requires the project's science environment.

```sh
uv run --frozen --extra research python scripts/peak_stability.py --check
```

Each panel declares its own ordered factor IDs. Within a cell, `full` is one Boolean, `drop_family` and `drop_clue` follow the corresponding ID lists, and `drop_joint` follows their Cartesian product with family outermost. JSON `null` represents an undefined calibration scale. The following standard-library example resolves the failed joint deletion in its native identifiers.

```python
import json
from itertools import product
from pathlib import Path

report = json.loads(Path("evidence/peak_stability.json").read_text())
panel = next(p for p in report["panels"] if (p["model"], p["contrast"]) == ("smol", "seal"))
cell = next(c for c in panel["cells"] if c["depth"] == panel["cuts"] - 1 and c["bandwidth"] == 0.70)
blocks = product(panel["family_ids"], panel["clue_ids"])
lost = [pair for pair, passed in zip(blocks, cell["drop_joint"], strict=True) if passed is False]
print(lost)  # [('postcard', 6)]
```

Install the wheel with `[stability]` to compute decisions or `[stability,plot]` to compute and visualize them. For other observations, the `semweft stability` command accepts projected calibration and held-out coordinates, native cuts, factor IDs and two sense labels. `semweft example` includes a small runnable dataset. [Input schema and commands](ANALYSIS.md#peak-stability-for-your-own-observations)
