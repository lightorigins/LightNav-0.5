"""Decoding over the action vocabulary: greedy, every other token masked out.

LightNav decodes with an allowlist of its action and pointing tokens (about 4.4k ids).
vLLM's ``allowed_token_ids`` stops at 1024 ids under the V2 model runner, so the mask is
a custom logits processor instead, switched on per request through ``extra_args``::

    llm = LLM(model=..., **engine_kwargs(config))        # registers ActionTokenMask
    llm.generate(request, sampling_params())              # extra_args={"lightnav_actions": True}
"""

import numpy as np
import torch

from vllm import SamplingParams
from vllm.config import VllmConfig
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext, LogitsProcessor, LogitsProcRequestState

EXTRA_ARG = "lightnav_actions"


def action_token_ids(tokenizer) -> list[int]:
    """Ids of every action and pointing token in the vocabulary, plus eos.

    Each family is probed from index 0 until the first missing id, so a checkpoint with a
    larger vocabulary is never cut off.
    """
    vocab = tokenizer.get_vocab()

    def probe(fmt) -> list[int]:
        out = []
        for i in range(65536):
            tid = vocab.get(fmt(i))
            if tid is None:
                break
            out.append(tid)
        return out

    ids = probe(lambda i: f"<traj_{i}>") + probe(lambda i: f"<tpos_{i}>")
    level = 0
    while level_ids := probe(lambda code, lvl=level: f"<act_l{lvl}_{code}>"):
        ids += level_ids
        level += 1
    ids += probe(lambda i: f"<apos_{i}>") + probe(lambda i: f"<opos_{i}>")
    posxy = [f"<pos_{i}>" for i in range(1000)] + [
        "<apos>",
        "<opos>",
        "<rotl>",
        "<rotr>",
        "<stop>",
        "<pstop>",
        "<pwait>",
        "<novis>",
    ]
    ids += [vocab[t] for t in posxy if t in vocab]
    if level == 0:
        raise ValueError("the tokenizer has no <act_l*> tokens; is this a LightNav RVQ checkpoint?")
    return list(dict.fromkeys(ids + [tokenizer.eos_token_id]))


def sampling_params(max_tokens: int = 64, **kwargs) -> SamplingParams:
    """Greedy decoding over the action and pointing vocabulary. The action tokens are
    special tokens, so they are kept in the output text."""
    kwargs.setdefault("skip_special_tokens", False)
    return SamplingParams(temperature=0.0, max_tokens=max_tokens, extra_args={EXTRA_ARG: True}, **kwargs)


class ActionTokenMask(LogitsProcessor):
    """Sets every logit outside :func:`action_token_ids` to -inf for the requests that ask
    for it (``extra_args={"lightnav_actions": True}``)."""

    def __init__(self, vllm_config: VllmConfig, req_states: LogitsProcRequestState):
        ids = action_token_ids(cached_tokenizer_from_config(vllm_config.model_config))
        self.bias = torch.full((req_states.vocab_size,), float("-inf"), device=req_states.device)
        self.bias[torch.tensor(ids, device=req_states.device)] = 0.0
        self.enabled_host = np.zeros(req_states.max_num_reqs, dtype=bool)
        self.enabled = torch.zeros(req_states.max_num_reqs, dtype=torch.bool, device=req_states.device)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        on = bool((sampling_params.extra_args or {}).get(EXTRA_ARG, False))
        self.enabled_host[req_idx] = on
        return on

    def apply_staged_writes(self) -> None:
        self.enabled.copy_(torch.from_numpy(self.enabled_host))

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        if not self.enabled_host[ctx.idx_mapping_np].any():
            return logits
        rows = self.enabled[ctx.expanded_idx_mapping].unsqueeze(1)
        return logits.add_(torch.where(rows, self.bias, 0.0))
