```{=latex}
\Needspace{\dimexpr0.5\textheight+9\baselineskip\relax}
```

## Which variance preserves the decoder?

![A and B measure how much training-state variance and squared readout weight the leading principal axes capture. C and D evaluate reconstruction on {{FIG_READOUT_TEST}} held-out cues, using explained variance and root-mean-square logit error. Diamonds use a single axis aligned to the known token contrast. The dashed baseline predicts the training mean on every cue. The readout axis accounts for {{FIG_ALIGNED_VAR}} of training variance and achieves a held-out error of {{FIG_READOUT_RMSE}} nats.](../../output/figures/readout_sweep.png){#fig:readout-sweep width=100%}
