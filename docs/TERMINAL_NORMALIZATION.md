# When adding the component effects predicts a different winner

In the [component reader](../editions/html/atlas/components.html), select a receiver, donor and token pair. At the terminal cut, record the receiver margin and the margins after the chart-only, fiber-only and whole-state edits. A margin is the intended token logit minus its alternative in natural-log units. The strict winner is determined by its sign. A tie has no strict winner.

The additive prediction is the chart-only margin plus the fiber-only margin minus the receiver margin. The observed whole-donor margin minus this prediction is the interaction. Even when the terminal residual stream is assembled by vector addition, each edited state passes through RMS normalization before the vocabulary head. The four denominators can differ. The reader exposes each term of the resulting identity and lets you compare the terms within a donor before averaging.

## Reproduce the measurement

Run the following in the science environment with the numerical package installed.

```sh
python scripts/terminal_components.py --check
python scripts/terminal_components_audit.py --check
```

The analysis reads the stored native denominators and both token logits. The scalar audit recalculates the signs and exact decomposition from the observation arrays. Compare the mean signed interaction to the mean absolute interaction to see whether opposite signs cancel. The finite-precision closure measures deviation from affine numerator addition. At earlier cuts, a suffix of attention and feed-forward blocks intervenes before the final normalization, so this terminal attribution does not identify the sources of earlier effects. [Observation design](COMPONENT_INTERACTIONS.md) · [Formal identity](manuscript/08p_terminal_interaction.md) · [Numerical audit](../evidence/terminal_components_audit.json)
