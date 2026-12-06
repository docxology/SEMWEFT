"""Independent item-level reconstruction of the field-strength experiment."""
from fractions import Fraction
from itertools import pairwise, product
import json
from pathlib import Path
import tomllib

import numpy as np

from semweft.transfer_panel import transfer_items


def validate(root: Path):
    plan = tomllib.loads((root / "data/training_weights.toml").read_text())
    grammar = tomllib.loads((root / plan["panel_source"]).read_text())
    _, panel_items = transfer_items(grammar["transfer"]["families"])
    summary = json.loads((root / "evidence/weight_results.json").read_bytes())
    times = plan["updates"]
    seeds = plan["seeds"]
    signs = np.array(list(product([-1, 1], repeat=len(seeds))))
    with np.load(root / "evidence/weight_items.npz", allow_pickle=False) as archive:
        winner = archive["winner"]
    offset = 0
    for panel, items in panel_items.items():
        size = len(items)
        targets = [i["target"] for i in items]
        correct = (winner[..., offset:offset + size] == targets).sum(axis=-1)
        offset += size
        result = summary["panels"][panel]
        np.testing.assert_array_equal(correct, result["correct_counts"])
        # Fractional trapezoids integrate each interval separately without using
        # the production grid weights, denominator or contrast implementation.
        def integral(counts):
            return sum(Fraction((t - s) * int(a + b), 2 * size * (times[-1] - times[0]))
                       for (s,t),(a,b) in zip(pairwise(times), pairwise(counts), strict=True))
        areas = [[integral(series) for series in by_arm] for by_arm in correct]
        def check(record, by_seed, endpoint):
            exact = np.array([int(area * record["denominator"]) for area in by_seed])
            for seed, area in zip(seeds, by_seed, strict=True):
                assert area == Fraction(record["numerators"][str(seed)], record["denominator"])
            np.testing.assert_allclose(float(sum(by_seed)/len(seeds)), record["mean"], atol=1e-14, rtol=0)
            np.testing.assert_allclose(endpoint, record["endpoint_mean"], atol=1e-14, rtol=0)
            n_extreme = np.sum(np.abs(signs @ exact) >= abs(exact.sum()))
            assert record["sign_reference"] == dict(assignments=len(signs), extreme=int(n_extreme), p_two_sided=n_extreme/len(signs))
            idx = np.random.default_rng(plan["bootstrap_seed"]).integers(len(seeds), size=(plan["bootstrap_draws"],len(seeds)))
            ci = np.quantile(exact[idx].mean(axis=1)/record["denominator"], [.025,.975])
            np.testing.assert_allclose(ci, record["bootstrap_95"], atol=1e-14, rtol=0)
            return n_extreme / len(signs)
        spec, endpoints = [], []
        for i, row in enumerate(result["curves"]):
            true, shuffled = 1 + 2*i, 2 + 2*i
            for key,a,b in [("field_gain",true,0),("shuffled_gain",shuffled,0),("specificity",true,shuffled)]:
                vals = [seed[a] - seed[b] for seed in areas]
                endpoint = (correct[:,a,-1] - correct[:,b,-1]).mean()/size
                check(row[key], vals, endpoint)
                if key == "specificity":
                    spec.append(vals)
                    endpoints.append(endpoint)
        probs = []
        for i, (previous, following) in enumerate(pairwise(spec)):
            vals = [after-before for before,after in zip(previous,following,strict=True)]
            probs.append(check(result["adjacent"][i], vals, endpoints[i+1]-endpoints[i]))
        if panel == plan["primary_panel"]:
            ordered = sorted(range(len(probs)),key=probs.__getitem__)
            threshold = 0
            for rank,i in enumerate(ordered):
                threshold = max(threshold,min(1,(len(probs)-rank)*probs[i]))
                assert threshold == result["adjacent"][i]["holm_p"]
    assert offset == winner.shape[-1]
