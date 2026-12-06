"""The unbiased field estimator and its matched training arm."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from semweft.field_mmd import classwise_target_mmd2
from semweft.training import BANDWIDTH, TARGET_SD, TARGETS
from semweft.training_controls import field_error
from semweft.training_unbiased_field import unbiased_field_error


def test_unbiased_loss_matches_the_reference_estimator():
    rng = np.random.default_rng(5)
    chart = rng.normal(size=(23, 2)) * 0.6
    labels = np.repeat(np.arange(4), [5, 6, 4, 8])
    rng.shuffle(labels)
    tensor, classes = torch.tensor(chart), torch.tensor(labels)
    for estimator, loss in (("u", unbiased_field_error), ("v", field_error)):
        reference = classwise_target_mmd2(chart, labels, TARGETS, bandwidth=BANDWIDTH, target_sd=TARGET_SD,
                                          estimator=estimator)
        assert float(loss(tensor, classes, TARGETS)) == pytest.approx(reference, rel=1e-12, abs=1e-12)


def test_self_pairs_are_the_only_difference():
    chart = torch.tensor([[0.1, -0.2], [0.4, 0.3], [-1.5, 1.4], [-1.4, 1.7]], dtype=torch.float64)
    labels = torch.tensor([0, 0, 1, 1])
    n = 2
    v, u = field_error(chart, labels, TARGETS), unbiased_field_error(chart, labels, TARGETS)
    within_u = [float(torch.exp(-(chart[a] - chart[b]).square().sum() / 2)) for a, b in ((0, 1), (2, 3))]
    excess = sum((1 - w) / n for w in within_u) / 2
    assert float(v - u) == pytest.approx(excess, rel=1e-12)


def test_a_singleton_class_is_refused():
    with pytest.raises(ValueError, match="two points"):
        unbiased_field_error(torch.zeros((3, 2)), torch.tensor([0, 0, 1]), TARGETS)


def test_both_arms_share_initial_tensors_and_minibatches():
    from semweft.training_unbiased_field import run_estimator_arm
    torch.set_num_threads(1)
    v = run_estimator_arm("field", 11, steps=2, save_steps=(0, 2))
    u = run_estimator_arm("field_u", 11, steps=2, save_steps=(0, 2))
    assert v["initial_sha256"] == u["initial_sha256"]
    assert v["batch_schedule_sha256"] == u["batch_schedule_sha256"]
    assert v["checkpoints"][0] == u["checkpoints"][0]
    assert v["checkpoints"][-1]["train"]["class_sd"] != u["checkpoints"][-1]["train"]["class_sd"]
    with pytest.raises(ValueError, match="Unknown estimator arm"):
        run_estimator_arm("center", 11, steps=0)


def test_exact_sign_test():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from training_unbiased_field import sign_test
    assert sign_test([1.0, 2.0, 3.0])["p_fraction"] == "1/4"
    assert sign_test([0.5, -0.5, 0.0]) == {"nonzero": 2, "positive": 1, "p_two_sided": 1.0, "p_fraction": "1/1"}
    assert sign_test([-0.1] * 10)["p_fraction"] == "1/512"
