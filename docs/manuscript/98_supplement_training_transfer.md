```{=latex}
\Needspace{\dimexpr0.06\textheight+4\baselineskip\relax}
```

## Training transfer across grammar frames {#sec:training-transfer-supplement}

| Reference | Legacy gain | New gain | Change | Interval | Holm $p$ | Final change |
|:---|---:|---:|---:|:---|---:|---:|
{{ST_TABLE}}

: Field-minus-reference accuracy gains in percentage points. Legacy and new gain integrate over the same training updates. Change subtracts legacy from new within each seed. The percentile interval resamples entire paired seeds. The Holm adjustment applies to the registered comparisons of the integrated change, and final change uses the last checkpoint. {#tbl:training-transfer}

| Reference | English old | English new | Python old | Python new | Omit a family |
|:---|---:|---:|---:|---:|:---|
{{ST_SENSITIVITY_TABLE}}

: Field-minus-reference budget gains by genre in percentage points. The last column gives the range of new-minus-legacy changes after leaving out each new family in turn while retaining the complete legacy panel. {#tbl:training-transfer-genre}
