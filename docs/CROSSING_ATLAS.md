# Read the crossed-material atlas

Open the [offline reader](../editions/html/atlas/crossing.html). Choose a checkpoint and noun. Each origin cell combines the format source shown in its row with the clue source shown in its column. The replication and dose studies supply both held and calibration materials. The common chart for each checkpoint, word and native cut is fitted exclusively on the calibration crossing. [Design and material inventory](../data/crossing_design.json)

## Follow a lexical anchor

Changing the native cut moves the measurement through decoder depth. Changing bandwidth repeats the registered density rule at that smoothing width. The origin matrix reports the full peak decision and the number of joint omissions that still pass. Select a cell to see which omitted formats and clues change its decision. A calibrated coordinate can be undefined when the training axis has negligible variance.

The density chart gives equal weight to both senses and shows the specific samples on the common calibrated PC1 axis. The gap curve orients the signed difference by the paired sense ordering of the calibration sample. A positive gap can coexist with a unimodal pooled density. Examine both at the same cut and scale. [Peak rule and material estimands](../data/crossing_estimands.json)

## Inspect the decision and the matched intervention

Keep the origin cell selected and compare rows and columns of the vocabulary matrix. A row fixes the pair of words shown on screen. A column chooses which two final vocabulary logits to subtract. Strict accuracy counts positive intended margins over all endings, including ties in the denominator. The centered measure first deducts the corresponding calibration preference. The donor effect compares the intended margins after opposite-sense and same-sense terminal transfers of matched length.

For an individual observation, set the actual format, clue, sense, displayed pair, order and donor clue. The inspector reproduces the exact prompt and both donor texts. The raw logits always appear in sense order. Their order on the screen can change with no change in the column definitions. The cue and intervention outcomes are measured at the decoder output and remain available when the anchor cut changes. [Study reduction](../scripts/crossing_analyze.py)

## Download a specific comparison

- The profile CSV includes decisions before and after every joint omission, selected registered slot identifiers, continuous anchor gaps, and factorial contrast estimates and omission ranges at every cut and registered width.
- The vocabulary CSV retains both token pairs and the explicit origins for every display–score cell. Accuracy in the file is a fraction. On screen it is displayed as a percentage.
- The case CSV has a row per scored token pair, with the full prompt, measured final logits, calibration offset, realized arm lengths and raw edited logits for the selected donor clue.
- The origin-cell CSV enumerates each recipient, printed ending, donor clue and scored token pair. Each row contains its own material IDs. A lexical prefix and intact logits can recur across rows. Count unique pre-choice prefixes for the anchor analysis and matched donor cases for the edit comparison.

The URL fragment keeps the selected checkpoint, word, cut, width, material origins and individual observation. Copy it to restore that selection on another local copy of the same release. A panel at an unresolved cut exposes the measured undefined status and the cue observations. [Release contents](../README.md)
