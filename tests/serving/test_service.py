"""NavService: sessions batched onto one engine, failures isolated per session."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from conftest import FakeEngine, frame, write_motion_bundle

from lightnav.agent import NavAgent
from lightnav.serving.service import NavService

MOVE, STOP = "<act_l0_1><act_l1_0>", "<act_l0_0><act_l1_0>"


class FakeVllmEngine(FakeEngine):
    """The batched API: one ViT call and one LLM call per batch; the reply is the instruction."""

    backend = "vllm_local"

    def __init__(self, **bundle):
        super().__init__(**bundle)
        self.batches: list[int] = []
        self.caches: list = []

    def new_vit_cache(self):
        return SimpleNamespace(clear=lambda: None)

    def vit_forward_batch(self, samples, vit_caches=None):
        self.caches = list(vit_caches)
        return [SimpleNamespace(sample=s, timings={"vit_cache_hits": 2}) for s in samples]

    def llm_generate_batch(self, items, max_new_tokens):
        self.batches.append(len(items))
        assert max_new_tokens == self.max_new_tokens
        return [item.sample["conversations"][0]["value"].split("task: ")[-1].split(".")[0] for item in items]


@pytest.fixture
def rvq(tmp_path):
    return write_motion_bundle(tmp_path)


def _session(service: NavService, instruction: str) -> NavAgent:
    session = service.make_session()
    session.reset(instruction)
    session.observe(frame())
    return session


async def _predict_all(service: NavService, sessions):
    await service.start()
    try:
        return await asyncio.gather(*(service.predict(s) for s in sessions), return_exceptions=True)
    finally:
        await service.stop()


async def test_concurrent_sessions_share_one_batched_decode(rvq, monkeypatch):
    engine = FakeVllmEngine()
    service = NavService(NavAgent(engine, rvq), max_batch_size=4, max_wait_ms=200)
    # The fake echoes each session's instruction back as its model output.
    monkeypatch.setattr(NavAgent, "build_sample", lambda self: {"conversations": [{"value": f"task: {self.instruction}."}]})
    sessions = [_session(service, text) for text in (MOVE, STOP, "<garbage>")]

    moving, stopped, failed = await _predict_all(service, sessions)

    assert engine.batches == [3]
    assert engine.caches == [s._vit_cache for s in sessions]  # each through its own ViT cache
    assert not moving.is_stop and moving.waypoints[0, 0] == pytest.approx(0.1)
    assert stopped.is_stop
    assert isinstance(failed, ValueError)  # one bad output does not fail the batch
    assert moving.timings["batch_size"] == 3.0 and moving.timings["vit_cache_hits"] == 2.0
    assert {"queue_wait_ms", "vit_ms", "llm_ms"} <= set(moving.timings)
    assert moving.latency_ms > 0


async def test_a_session_whose_sample_cannot_be_built_fails_alone(rvq, monkeypatch):
    engine = FakeVllmEngine()
    service = NavService(NavAgent(engine, rvq), max_batch_size=4, max_wait_ms=200)

    def build_sample(self):
        if self.instruction == "broken":
            raise ValueError("this checkpoint's prompt needs an embodiment block")
        return {"conversations": [{"value": f"task: {self.instruction}."}]}

    monkeypatch.setattr(NavAgent, "build_sample", build_sample)

    failed, moving = await _predict_all(service, [_session(service, "broken"), _session(service, MOVE)])

    assert isinstance(failed, ValueError) and not moving.is_stop
    assert engine.batches == [1]


async def test_hf_backend_generates_per_session(rvq):
    engine = FakeEngine(texts=[MOVE, STOP])
    service = NavService(NavAgent(engine, rvq, task="tracking"), max_batch_size=1)
    sessions = [_session(service, "a"), _session(service, "b")]
    assert sessions[0].task == "tracking" and sessions[0] is not sessions[1]

    first, second = await _predict_all(service, sessions)

    assert (first.is_stop, second.is_stop) == (False, True)
    assert first.timings["llm_ms"] == 1.0 and len(engine.samples) == 2


async def test_predict_needs_a_frame(rvq):
    service = NavService(NavAgent(FakeEngine(), rvq))
    with pytest.raises(RuntimeError, match="empty observation buffer"):
        await service.predict(service.make_session())
