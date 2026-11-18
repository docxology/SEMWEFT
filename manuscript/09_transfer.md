# Do semantic peaks transfer between decoders? {#sec:cross-transfer}

We returned to the four original ambiguous words with a new set of contexts, then added *bass* (fish or music) and *mouse* (animal or computer). A financial *bank* and the side of a river can yield two modes in one decoder's projection. The replication question is whether another trained decoder separates the same senses when both encounter new ways of presenting the evidence. We used the Qwen checkpoint from [@sec:depth-study] alongside the independently pretrained SmolLM2-135M base model [@benallal2025]. The comparison holds the text, advertised choices and family assignments fixed. Each tokenizer supplies its own token IDs, and each model supplies its own frame.

::: {.definition #def:joint-peak title="Matched peak replication"}
A contrast replicates at a specified bandwidth and residual cut if both models have exactly two sufficiently prominent maxima close to their respective held-out sense medians, and both retain a matched pair after removal of every one of the same evaluation families. A third prominent maximum fails the criterion.
:::

For each family $g$ in the evaluation roster $G$, let $H_{mc}(B,h)$ indicate that the registered peak-and-median rule succeeds in model $m$ for contrast $c$, bandwidth $h$ and family collection $B$. The paired criterion in [@def:joint-peak] is

$$
R_c(h)=\prod_{m}\left[H_{mc}(G,h)\prod_{g\in G}H_{mc}(G\setminus\{g\},h)\right].
$$ {#eq:joint-peak}

The anchor is the word in its disambiguating context, before the sentence listing the possible answers. At each cut we apply the model's final normalization to the raw anchor residual and fit its first principal component using only the training families for that contrast. Bandwidth is expressed in training standard deviations along that axis. The detector evaluates {{X_NGRID}} grid points and requires prominence of {{X_PROMINENCE}}% of peak density. Median matching allows {{X_MATCH}} training SD of location error and requires {{X_SEP}} SD separation between the two medians. Orientation and dimensional scale may differ across models. Because sense matching uses peak locations relative to the model's own medians, a sign flip of the PCA axis leaves [@eq:joint-peak] invariant. A training axis with zero resolved variance has no test at that cut.

The protocol froze {{X_FAMILIES}} families, {{X_PAIRS}} contrasts, both senses and {{X_VARIANTS}} wording variants before capture. Both tokenizers accepted the target continuations as single tokens for all {{X_PROMPTS}} texts. Matched families enter the stability analysis as blocks. We enumerate {{X_BOOT}} ordered family bootstrap samples at the primary bandwidth, allowing a family to appear more than once and using the same draw for both models. A second control keeps every coordinate fixed and swaps the two sense labels together within any subset of evaluation families ({{X_SWAPS}} assignments). The first calculation measures sensitivity to the observed family mixture. The second measures how often fixed modes could still be matched after the labels are changed. Neither distribution resamples models or refits a training frame.
