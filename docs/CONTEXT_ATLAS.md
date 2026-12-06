# Reading the new-context intervention atlas

The portable reader connects a held lexical prefix, its later answer cue and its matched donor prompts. It opens directly from the offline editions archive. The controls and CSV downloads work from a local file. Copy the address after selecting a case to preserve its settings. [Open the context atlas](../editions/html/atlas/context.html) · [Registered prompt materials](../data/transfer_design.json) · [Acquisition protocol](TRANSFER_EXPERIMENT.md)

## Find a peak and inspect the underlying trajectories

Choose the decoder and noun. The peak map uses one column per native cut and one row per bandwidth in calibration standard deviations. A full-panel pass qualifies as omission-sensitive when at least one registered format, clue or joint omission fails. “Undefined” identifies a cut at which the calibration axis could not be resolved. Clicking a cell or using the bandwidth and anchor cut menus exposes the full decision and every omission outcome.

In the individual case panel, the lexical trajectories follow both intended senses of the chosen format and clue slot. The positive direction points toward the second calibration sense when the calibration contrast is resolved. The origin and unit of each axis come from its own training prefixes. The paired lines can therefore be compared within a cut. Vertical changes across cuts measure a succession of separately calibrated coordinates. [Peak rule and omission method](PEAK_STABILITY.md)

## Compare the fiber edit and the whole donor state

The mean chart shows the final change in the recipient’s intended token margin when switching from a same-sense to an opposite-sense donor. Choose a token vocabulary to see its effect separately. The table retains the pooled and vocabulary-specific estimates together. Joint ranges span deletion of one format and one clue, removing that clue from recipient and donor roles. The winner column gives the number of strict opposite winners over the number of matched comparisons, including ties in the denominator.

Fiber edits project away the fitted cue plane and match the two displacement lengths. Whole-state edits copy observed donor activations into the recipient at the selected cut. Their lengths can differ. The remaining decoder computation determines both final logits. A difference between these manipulations can reflect both displacement direction and length.

## Trace a real case

Select the format, recipient clue, intended sense, token pair, printed option order and donor clue. Read all three printed prompts. Change the intervention cut to update the table of raw final logits, intended-minus-alternative margins in nats and native residual displacement lengths. The CSV saves the intact state and all four edit arms at every measured cut for the selected case, with full numerical precision. An exact tie has zero intended margin and contributes no strict winner disagreement. [Compact model scores and estimands](../evidence/transfer_results.json)
