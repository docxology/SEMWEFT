# Anchor patching, a second model family and a preselected loss weight

Three registered studies, each run after registration and archived with a check mode.

## Does the state at the word reach the answer?

A new battery of 512 prompts on *seal* and *bat* places the disambiguating clue before or after the anchor sentence, with the same segments and the same token length in every tokenizer. Each prompt's residual at the anchor, or at the answer cue, is replaced with that of the matched opposite-sense prompt at five depths, and the rest of the decoder runs. [Design](../data/anchor_design.json) · [Registration](../evidence/anchor_registration.json) · [Results](../evidence/anchor_results.json)

| Checkpoint | Largest mean anchor effect, clue first (nats) | Reversed winners of 256 |
|---|---|---|
| Qwen3-0.6B, post-trained | −0.281 at 1/4 depth | 14 |
| Qwen3-0.6B-Base | −0.249 at 1/4 depth | 28 |
| SmolLM2-135M | −0.269 at 3/4 depth | 30 |
| SmolLM2-135M-Instruct | −0.140 at 3/4 depth | 7 |

The structural controls are exactly zero: the embedding cut, the terminal anchor cut, and every anchor patch when the clue follows the anchor. Choices on this battery are close to chance, so the result is a shift of the margin, not of accuracy. A mechanics check on eight prompts of one checkpoint preceded registration and is recorded in it.

## A second model family

Both earlier batteries were replayed on `HuggingFaceTB/SmolLM2-135M-Instruct` at revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`, which shares the base tokenizer. [Design](../data/family_design.json) · [Results](../evidence/family_results.json)

| Measure | SmolLM2 base | SmolLM2 instruct |
|---|---|---|
| *seal* chart and fiber allocations (nats) | −1.253, +1.592 | −0.543, +0.781 |
| Additive-prediction failures, component battery | 17 | 0 |
| Eight-noun held wins of 2,048 | 1,331 | 1,300 |
| Eight-noun terminal fiber effect (nats) | −0.070 | −0.336 |
| Nouns passing under every omission | 6 | 3 |

Post-training shrinks the opposing allocations and moves the terminal fiber effect negative, as it did in Qwen (+0.271 → −0.471), while displayed choices change little.

## A loss weight fixed in advance

The field-weight study's held grammar panel is the validation set; its largest true-minus-shuffled advantage fixes the weight at 2.0. Eight new frames written from the closed training vocabulary (four English, four Python, 128 cases) are scored once on ten fresh seeds. [Design](../data/validation_grammar.json) · [Results](../evidence/validation_grammar.json)

| Contrast on the new frames (points) | Update-integrated | Exact interval | Seeds positive |
|---|---|---|---|
| Field minus shuffled | +5.50 | [+2.72, +8.39] | 9 of 10 |
| Field minus ordinary | +11.30 | [+6.50, +15.54] | 8 of 10 |

## Reproduce

```sh
python scripts/anchor_run.py --checkpoint qwen_post --snapshot /path/to/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca
python scripts/anchor_run.py --check
python scripts/family_study.py --check
python scripts/validation_grammar.py --arm field --target "$runs/field.json"
python scripts/validation_grammar.py --check
```

Each capture refuses snapshot bytes that differ from its registration. The anchor capture takes about 15 minutes per Qwen checkpoint on one CPU thread.
