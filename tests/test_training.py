from random import Random

import pytest
import torch

from semweft.training import (
    Dataset, Decoder, TARGETS, emission_field_error, evaluate,
)
from semweft.training_corpus import SENSES, build_corpus, corpus_digest


def test_whole_family_split_and_readout_clock():
    vocab, rows = build_corpus()
    train = {r.family for r in rows if r.split == "train"}
    test = {r.family for r in rows if r.split == "test"}
    assert train.isdisjoint(test)
    assert len(rows) == len({r.uid for r in rows}) == 160
    assert len(test) == 4 and len(train) == 6
    assert all(vocab[r.ids[r.read_at + 1]] == SENSES[r.label].continuation for r in rows)
    assert corpus_digest(vocab, rows) == corpus_digest(*build_corpus())


def test_balance_pairing_and_fixed_orientation():
    dataset = Dataset()
    left, right = dataset.batch(Random(17)), dataset.batch(Random(17))
    assert torch.equal(left, right)
    assert dataset.labels[left].bincount().tolist() == [4] * len(SENSES)
    labels = torch.arange(4).repeat_interleave(8)
    centres = torch.tensor(TARGETS).repeat_interleave(8, dim=0)
    assert emission_field_error(centres, labels) < emission_field_error(centres, labels.roll(8))


def test_no_future_tokens_leak_into_next_token_prediction():
    torch.manual_seed(77)
    data = Dataset()
    model = Decoder(len(data.vocab), data.context).eval()
    ids = data.inputs[:1].clone()
    cut = data.rows[0].read_at
    with torch.inference_mode():
        expected, _ = model(ids)
        ids[:, cut+1:] = (ids[:, cut+1:] + 1) % len(data.vocab)
        actual, _ = model(ids)
    assert torch.equal(expected[:, :cut+1], actual[:, :cut+1])
    metrics = evaluate(model, data, "test")
    assert 0 <= metrics["continuation_accuracy"] <= 1
    assert metrics["next_token_nll"] > 0


def test_gaussian_kernel_formula_against_singleton():
    x = torch.tensor([TARGETS[0]])
    sigma2 = 0.35 ** 2
    expected = 1 + 1 / (1 + 2 * sigma2) - 2 / (1 + sigma2)
    assert float(emission_field_error(x, torch.tensor([0]))) == pytest.approx(expected, abs=1e-6)
