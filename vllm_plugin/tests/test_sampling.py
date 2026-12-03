from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_lightnav import sampling
from vllm_lightnav.sampling import EXTRA_ARG, ActionTokenMask, action_token_ids, sampling_params


class FakeTokenizer:
    eos_token_id = 1

    def __init__(self, tokens):
        self.vocab = {tok: i for i, tok in enumerate(["<pad>", "<|im_end|>", *tokens])}

    def get_vocab(self):
        return dict(self.vocab)


TOKENS = ["hello", "<act_l0_0>", "<act_l0_1>", "<act_l1_0>", "<act_l0_3>", "<apos_0>", "<pos_0>", "<pos_1>", "<novis>"]


def test_action_token_ids():
    tok = FakeTokenizer(TOKENS)
    v = tok.vocab
    # Families are probed up to the first gap: <act_l0_3> after the missing <act_l0_2> is not an action token.
    assert action_token_ids(tok) == [
        v["<act_l0_0>"],
        v["<act_l0_1>"],
        v["<act_l1_0>"],
        v["<apos_0>"],
        v["<pos_0>"],
        v["<pos_1>"],
        v["<novis>"],
        1,
    ]


def test_action_token_ids_needs_rvq_vocabulary():
    with pytest.raises(ValueError):
        action_token_ids(FakeTokenizer(["<pos_0>"]))


def test_sampling_params():
    params = sampling_params(max_tokens=16, logprobs=2)
    assert params.temperature == 0.0 and params.max_tokens == 16 and params.logprobs == 2
    assert params.extra_args == {EXTRA_ARG: True} and params.skip_special_tokens is False


def test_action_token_mask(monkeypatch):
    tok = FakeTokenizer(TOKENS)
    vocab_size = len(tok.vocab) + 3
    monkeypatch.setattr(sampling, "cached_tokenizer_from_config", lambda model_config: tok)
    mask = ActionTokenMask(
        SimpleNamespace(model_config=None), SimpleNamespace(device="cpu", max_num_reqs=4, vocab_size=vocab_size)
    )
    assert mask.add_request(2, sampling_params()) is True
    assert mask.add_request(0, SimpleNamespace(extra_args=None)) is False
    mask.apply_staged_writes()

    logits = torch.randn(2, vocab_size)
    original = logits.clone()
    ctx = SimpleNamespace(expanded_idx_mapping=torch.tensor([2, 0]), idx_mapping_np=np.array([2, 0]))
    out = mask.apply(logits, ctx)

    allowed = torch.zeros(vocab_size, dtype=torch.bool)
    allowed[action_token_ids(tok)] = True
    assert torch.equal(out[0, allowed], original[0, allowed])
    assert torch.isneginf(out[0, ~allowed]).all()
    assert torch.equal(out[1], original[1])
    # The greedy pick is the best allowed token.
    assert int(out[0].argmax()) == int(torch.where(allowed, original[0], -torch.inf).argmax())


def test_action_token_mask_skips_batches_without_it(monkeypatch):
    tok = FakeTokenizer(TOKENS)
    monkeypatch.setattr(sampling, "cached_tokenizer_from_config", lambda model_config: tok)
    mask = ActionTokenMask(
        SimpleNamespace(model_config=None), SimpleNamespace(device="cpu", max_num_reqs=2, vocab_size=20)
    )
    mask.add_request(1, SimpleNamespace(extra_args={}))
    mask.apply_staged_writes()
    logits = torch.randn(1, 20)
    original = logits.clone()
    assert torch.equal(
        mask.apply(logits, SimpleNamespace(expanded_idx_mapping=torch.tensor([1]), idx_mapping_np=np.array([1]))),
        original,
    )
