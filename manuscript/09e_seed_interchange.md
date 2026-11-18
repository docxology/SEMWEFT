## Swapping fibers between matched prompts after training {#sec:seed-interchange}

The trained decoder permits a controlled test of [@def:suffix-effect]. We froze {{CSEED_N}} additional initialization and minibatch seeds before fitting the {{CSEED_ARMS}} original objectives. The corpus and training conditions follow [@sec:seed-replication]. With fresh weights, which information can we transplant from a different prompt at the decision site and still change the *deployed* vocabulary head? Interchange interventions pair naturally occurring donor and recipient activations and test the resulting network output [@geiger2021].

For each of the {{CSEED_HELD}} held-out recipients, the opposite-sense donor shares its prompt family, noun and cue ordinal. For example, *river* and *credit* occupy the same ordinal for opposite senses of *bank*. The control donor shares the recipient's sense and uses the next cue in the same list, cycling at the end. At each cut we edit the unnormalized residual of the single decision token. All other positions keep their recipient states, so a subsequent attention block can still read the recipient's original context. The projector $P$ selects the {{CSEED_CHART_DIM}} native coordinates on which the field training loss acts after final normalization. With $r$ the recipient site and $d$ the matched donor site, the interchange operator is

$$
T_F(r,d)=Pr+(I-P)d,\qquad T_C(r,d)=Pd+(I-P)r.
$$ {#eq:seed-interchange}

We replay the remaining blocks, normalization and readout after each edit in [@eq:seed-interchange]. The primary outcome for a seed is its mean final target-minus-foil margin under opposite-sense fiber transfer minus the same margin under same-sense fiber transfer. A negative value means the opposing donor weakened the recipient's preference relative to the control donor. A separate change of winner compares the edited and unedited models. Repeated edits of one checkpoint share a seed and the same held-out cases.

::: {.proposition #prop:terminal-donor title="Terminal full-donor identity"}
If every operation after the edited cut acts separately at each position, replacing the full decision-site residual with a matched donor's residual yields the donor's entire vocabulary-logit vector at that position.
:::

After the last block, the trained decoder applies the same deterministic normalization and affine vocabulary head to each position. Evaluating that composition at the donor residual proves [@prop:terminal-donor]. Across {{CSEED_N_CKPT}} checkpoints, the maximum absolute error for this identity was {{CSEED_MAX_DONOR}} logits. The identity edit also gave a maximum error of {{CSEED_MAX_SHAM}}. At the embedding cut, the paired donors and recipients have identical decision tokens and positions. Their initial decision-site vectors therefore coincide. The observed zero for the donor swaps at this cut is a design control.

| Cut | Controlled change, nats [{{CSEED_CI}}% interval] | Holm $p$ | Fiber flips (%) | Chart flips (%) |
|:---|:---|---:|---:|---:|
{{CSEED_ROWS}}

: Final predictions of field-trained models at {{CSEED_STEPS}} steps. The controlled change compares opposite- and same-sense fiber transfer. The last columns compare each opposite-sense transfer with the recipient's unedited pair preference. {#tbl:causal-seed-donors}

Every new seed showed a lower target margin after opposite-sense fiber transfer than after the same-sense control at both contextualized cuts. The paired interval uses {{CSEED_BOOT}} resamples of whole seeds. Holm adjustment covers the {{CSEED_DEPTH_N}} registered cut tests under the within-seed sign-symmetry reference [@holm1979; @winkler2014]. The high terminal flip rate in [@tbl:causal-seed-donors] localizes a functional difference to this intervention on the trained coordinate complement. Its dimensionality, donor displacement and semantic content all differ from the chart swap. A comparison of flip rates alone cannot assign the effect to semantic content per coordinate.

The measured baseline and the opposite-donor fiber, chart and full swaps form a complete factorial design. If $g_{ab}$ is the final target-minus-foil margin with chart source $a$ and fiber source $b$ (recipient or donor), their descriptive interaction is

$$
\eta(r,d)=g_{dd}-g_{dr}-g_{rd}+g_{rr}.
$$ {#eq:seed-factorial}

At the terminal cut, [@prop:terminal-donor] makes the downstream map positionwise. Reversing a donor pair exchanges the chart and fiber source labels and reverses the target-minus-foil orientation. Thus the two reciprocal interactions in [@eq:seed-factorial] sum to zero even for a nonlinear normalization and head. The mean signed terminal interaction was {{CSEED_FACT_MEAN}} nats. Taking absolute values *before* averaging gave {{CSEED_FACT_ABS}} nats, with an individual maximum of {{CSEED_FACT_MAX}}. At earlier cuts, later attention can still read each original prompt, so this cancellation need not hold. These post hoc factorial summaries reuse the measured edits and carry no additional primary test.

The {{CSEED_N_FITS}} fresh fits also replicate the original accuracy comparison. At the endpoint, field training raised whole-vocabulary held-out accuracy by {{CSEED_ORDINARY_GAIN}} percentage points against ordinary training (paired {{CSEED_CI}}% interval [{{CSEED_ORDINARY_LO}}, {{CSEED_ORDINARY_HI}}], Holm $p={{CSEED_ORDINARY_P}}$), and by {{CSEED_SHUFFLED_GAIN}} points against shuffled training ([{{CSEED_SHUFFLED_LO}}, {{CSEED_SHUFFLED_HI}}], $p={{CSEED_SHUFFLED_P}}$). These two prespecified accuracy comparisons have their own multiplicity adjustment. Independent reloads reproduced {{CSEED_N_SPLIT}} train and held-out evaluations. Two complete suffix executions yielded identical bytes for all {{CSEED_LOGITS}} vocabulary logits. A separate implementation inserted each edit into the model's ordinary forward call with a hook and recovered the same {{CSEED_LOGITS}} final logits exactly. The training and intervention contrasts condition on the fixed corpus, word-token vocabulary, optimization schedule and donor policy.
