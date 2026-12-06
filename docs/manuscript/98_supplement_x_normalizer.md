```{=latex}
\Needspace{\dimexpr0.06\textheight+4\baselineskip\relax}
```

## Measured terminal normalization {#sec:terminal-normalizer-supplement}

| Decoder | Word | Donor | Mean | Mean abs. | Disagreements | Closure |
|:---|:---|:---|---:|---:|---:|---:|
{{RMS_TABLE}}

: Terminal chart–fiber interactions in nats. Each row keeps the donor sense relative to the receiver fixed. Disagreements count strict opposite signs between the observed joint margin and the sum of the separate changes added to the receiver margin. Closure gives the largest absolute pre-normalization numerator error expressed in final-margin units. {#tbl:terminal-normalization}

| Decoder | Word | Donor | Disagreements | Mean | Mean abs. | Median abs. | Upper decile abs. | Max abs. |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|
{{LG_ADD_TABLE}}

: Distribution of the terminal chart–fiber interaction in nats for each donor sense. Disagreements count strict opposite signs between the observed joint margin and the additive prediction from separately normalized one-component margins. Signed means of opposite-sense panels vanish by donor reciprocity while their magnitudes remain. {#tbl:additive-donors}

| Distance from a tie below (nats) | Cases | Disagreements among them |
|---:|---:|---:|
{{LG_ADD_BAND_TABLE}}

: Sensitivity of the strict-winner comparison to near ties across all {{RMS_N}} terminal donor cases. Distance is the smaller absolute value of the observed joint margin and the additive prediction. No margin in either set was exactly zero. {#tbl:tie-bands}
