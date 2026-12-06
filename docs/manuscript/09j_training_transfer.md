## Does the training advantage travel to new grammar frames? {#sec:training-transfer}

The previous cohort repeatedly evaluated the same held prompts. This leaves open whether the field objective helped the decoder learn the distinction between senses or merely helped on the selected test forms. We wrote {{ST_FAMILIES}} additional grammar frames that recombine tokens already available to the model. Every frame appears with every original sense and lexical cue. English constructions vary where the word and its disambiguating clue appear. Python constructions change dictionary nesting, equality order, or the argument name in a definition. The registered training corpus stays fixed. The new panel contains {{ST_NEW}} examples and the legacy panel {{ST_OLD}}. The transfer question concerns syntactic recombination conditional on familiar cues.

::: {.definition #def:panel-transport title="Paired change of a training advantage"}
Let $\Gamma_{ir}^{\mathrm{legacy}}$ and $\Gamma_{ir}^{\mathrm{new}}$ denote the normalized update-integral in [@eq:budget-gain] for field minus reference objective $r$ within seed $i$, evaluated on the legacy and the new panel. Over the set $G$ of matched seeds, the mean change across materials is
:::

$$
T_r=\frac{\sum_{i\in G}\bigl(\Gamma_{ir}^{\mathrm{new}}-\Gamma_{ir}^{\mathrm{legacy}}\bigr)}{\lvert G\rvert}.
$$ {#eq:panel-transport}

We fitted {{ST_FITS}} small decoders from the {{ST_SEEDS}} paired seeds of a new grammar-transfer cohort. Every saved state was evaluated on both panels. A correct choice requires the intended continuation to win among all {{ST_VOCAB}} vocabulary entries. The ordinary and shuffled-label arms supply the registered references. Reopening {{ST_CK}} checkpoints and grouping the decision prefixes into batches of exactly equal length reproduced all {{ST_PRED}} winners. The largest absolute discrepancy in the target-versus-best-other margin was {{ST_WORST}} nats.

On the new materials, the field objective raised budget-averaged accuracy by {{ST_ORDINARY_GAIN}} percentage points against ordinary training and {{ST_SHUFFLED_GAIN}} against shuffled labels. Relative to the same seeds on the legacy panel, the gains changed by {{ST_ORDINARY_SHIFT}} and {{ST_SHUFFLED_SHIFT}} points, respectively. The adjusted whole-seed sign probabilities were {{ST_ORDINARY_P}} and {{ST_SHUFFLED_P}}. The estimates are compatible with a field advantage on the new grammar frames. Evidence that the advantage itself increased across panels is less decisive. Conditioning on each grammar genre and omitting each new family in turn makes the material dependence directly inspectable [@fig:training-transfer; @tbl:training-transfer; @tbl:training-transfer-genre].
