# Generalization across lexical cues and presentation families

The crossed study recorded two frozen language models on the same 1,536 authored texts. Each word has eight matched opposite-sense clue pairs and appears in eight presentation formats. Four formats and four clue pairs calibrate the charts. Four separate formats and four separate clue pairs evaluate transfer. Both orders of the two continuation options appear after every lexical context. The registration fixes prompt construction, the anchor and cue sites, crossings, scale choices, primary mode rule, resampling units and output contrasts. All 96 situation clauses are distinct. Within each word, the two clue vocabularies share no literal lowercased content-word types after application of the recorded stop list. Morphological relatives and BPE pieces can overlap. [Registered design](../data/lexical_design.json) · [Pre-inference tokenizer and design check](../evidence/lexical_registration.json)

## Read the evidence

| File | Contents |
|---|---|
| [lexical_manifest.json](../evidence/lexical_manifest.json) | Ordered prompt identifiers, token IDs for the output alternatives, snapshot identities, raw file digests, source bindings, independent execution receipt digests and anchor invariance checks |
| [lexical_observations.npz](../evidence/lexical_observations.npz) | Arrays named `qwen_pc1`, `smol_pc1`, `qwen_logits`, and `smol_logits`. Axis zero is the shared prompt roster. PC1 uses native completed blocks on axis one. The two logit columns follow the semantic choice order in the design |
| [lexical_results.json](../evidence/lexical_results.json) | 5,760 word-by-condition-by-model-by-cut-by-width observations. Each of 48 terminal cells retains the gap matrix for its four-by-four crossing, all eight deletion outcomes, sign references, exhaustive crossed bootstrap interval and paired order measurements |

On the four doubly held-out families and four doubly held-out clue pairs, five words retained two registered peaks in both models. *Bat* in Qwen produced one prominent mode at 0.35 training SD even though all 16 sense gaps had the training orientation. Its two modes in SmolLM2 survived every single-factor deletion. All other test words passed the primary criterion in both models. Wider or narrower bandwidths can yield a different mode count. The 0.18-SD doubly held-out *bat* maps in both models had three detected modes. The 1.10-SD doubly held-out maps all had one.

The signed diagnostic and the geometric criterion ask different questions. PCA uses no labels during fitting. Training sense means only fix its sign. To form a paired sense gap, compare the two senses under one format and one matched clue-pair identity. Its signed magnitude uses the standard deviation of the training projections. The crossed bootstrap draws both axes of that table with replacement using all 65,536 ordered combinations. Family-flip and clue-flip distributions each use 16 separate sign assignments and their own symmetry assumption. They condition on the model, corpus and fitted chart. Repeated option orders enter the anchor analysis once. The donors and other experiments can reuse the raw cue states for their own estimands. [Owen's crossed bootstrap](https://doi.org/10.1214/07-AOAS122)

Every prompt ends at the identical answer cue for its order pair. The order comparison reverses the options only and scores the actual emitted pair logits in a fixed canonical token order. Preference uses the first semantic token on an exact tie. A tie-free change occurs precisely when the absolute half-difference of the order-specific margins exceeds the absolute midpoint. The measured doubly held-out pairs had zero tied margins in either model. Both tokenizers composed each full prompt with each candidate as an unchanged prefix plus one token. The exact hook at the lexical site precedes the answer list. Across every captured coordinate there, maximum difference between the paired orders was zero. [Order-sensitivity study](https://aclanthology.org/2024.findings-naacl.130/)

## Inspect the native layer and bandwidth grid

Open the generalization atlas locally. Choose a word and a calibration or held-out condition. The two peak-count surfaces retain each model’s native depth, with 29 cuts for Qwen and 31 for SmolLM2 at four kernel widths. A dot marks a cell that meets the two-mode sense-association rule at that cut and width. Hatching marks an unresolved calibration scale. Use the arrow keys to inspect neighboring cells. For the chosen word and condition, “Inspect both models’ data” opens the 240-row table and downloadable full-precision CSV. The single-cell markers show the selected sample’s mode test. The deletion results give the separate test of robustness to losing a family or clue. [Interactive atlas](../editions/html/atlas/generalization.html) · [Compact cell and deletion results](../evidence/lexical_results.json)

## Reproduce

The compact check requires the pinned research Python with NumPy and SciPy. Run from a source checkout.

```sh
"$SCIENCE_PYTHON" scripts/lexical_analyze.py --check
```

The following commands collect the baseline in four independent external workspaces. `QWEN_SNAPSHOT` and `SMOL_SNAPSHOT` identify the hash-verified local model revisions in `data/causal_protocol.json`. Each directory name must itself equal the exact revision. The offline macOS launcher checks model and tokenizer hashes before and after the inference process, checks training-library versions, denies network access, and limits each process to one CPU thread and one hour. Each loop iteration needs an unused workspace. Both Qwen copies together use about 0.7 GiB for raw arrays, and both SmolLM2 copies use about 0.4 GiB.

```sh
for replay in a b; do
    "$SCIENCE_PYTHON" scripts/lexical_run.py --model qwen --snapshot "$QWEN_SNAPSHOT" \
        --workspace "$SESSION_ROOT/lexical-qwen-$replay" --science-python "$SCIENCE_PYTHON"
    "$SCIENCE_PYTHON" scripts/lexical_run.py --model smol --snapshot "$SMOL_SNAPSHOT" \
        --workspace "$SESSION_ROOT/lexical-smol-$replay" --science-python "$SCIENCE_PYTHON"
done
"$SCIENCE_PYTHON" scripts/lexical_analyze.py --sessions "$SESSION_ROOT" --check
```

Every raw session contains `capture.json` with both logits, full prompt tokens and anchor/cue offsets, and `states.npz` with raw residuals at every cut at both sites, the final RMSNorm weights and its epsilon. The collection verifier checks capture bytes against an independent session, reconstructs the published charts from the raw arrays, re-evaluates peak detection and family/clue deletion and checks every reported endpoint. To write a new compact archive from independent generated workspaces, supply `--evidence /path/to/new/archive` and omit `--check`.

The follow-up peak stability analysis extends the deletion test across decoder cuts and smoothing widths in the double holdout. The joint omission removes both the specified format and paired clue. [Crossed peak stability](PEAK_STABILITY.md)
