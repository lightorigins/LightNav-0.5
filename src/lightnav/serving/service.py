"""One shared engine behind a micro-batching scheduler.

Every connection owns a :class:`NavAgent` session (frame buffer, robot body, camera, ViT
cache); ``predict()`` enqueues the session and awaits its slot of the next batch.
"""

from __future__ import annotations

import logging
import time

from lightnav.agent import NavAgent, Prediction
from lightnav.serving.batcher import MicroBatchScheduler

logger = logging.getLogger(__name__)


class NavService:
    def __init__(self, agent: NavAgent, *, max_batch_size: int = 8, max_wait_ms: float = 8.0) -> None:
        """``agent`` supplies the engine, the action tokenizer and the task (see ``build_agent``)."""
        self.engine = agent.engine
        self.rvq = agent.rvq
        self.task = agent.task
        self.scheduler = MicroBatchScheduler(self._infer_batch, max_batch_size=max_batch_size, max_wait_ms=max_wait_ms)

    async def start(self) -> None:
        await self.scheduler.start()

    async def stop(self) -> None:
        await self.scheduler.stop()

    def make_session(self, client_id: str | None = None) -> NavAgent:
        return NavAgent(self.engine, self.rvq, task=self.task, client_id=client_id)

    def _generate(self, sessions: list[NavAgent]) -> list[tuple[str, dict] | Exception]:
        """Model text + stage timings per session, or the exception that session's sample raised."""
        engine = self.engine
        out: list[tuple[str, dict] | Exception] = []
        if engine.backend == "hf":
            # transformers.generate runs ViT + LLM in one call per session.
            for session in sessions:
                try:
                    text, llm_ms = engine.generate(session.build_sample())
                    out.append((text, {"llm_ms": llm_ms}))
                except ValueError as exc:
                    out.append(exc)
            return out
        built = []
        for session in sessions:
            try:
                built.append(session.build_sample())
            except ValueError as exc:
                built.append(exc)
        ok = [i for i, sample in enumerate(built) if not isinstance(sample, Exception)]
        t0 = time.monotonic()
        vit = engine.vit_forward_batch([built[i] for i in ok], vit_caches=[sessions[i]._vit_cache for i in ok])
        t1 = time.monotonic()
        texts = engine.llm_generate_batch(vit, engine.max_new_tokens) if ok else []
        stage = {"vit_ms": (t1 - t0) * 1000.0, "llm_ms": (time.monotonic() - t1) * 1000.0}
        out = list(built)
        for i, result, text in zip(ok, vit, texts):
            out[i] = (text, {**{k: float(v) for k, v in result.timings.items()}, **stage})
        return out

    def _infer_batch(self, requests: list[tuple[NavAgent, float]]) -> list[Prediction | Exception]:
        """Runs in the scheduler's executor thread. One entry per session: its prediction, or
        the ``ValueError`` its own sample / output raised (other sessions are unaffected)."""
        t0 = time.monotonic()
        sessions = [session for session, _ in requests]
        out: list[Prediction | Exception] = []
        for (session, submitted_at), generated in zip(requests, self._generate(sessions)):
            if isinstance(generated, Exception):
                out.append(generated)
                continue
            text, timings = generated
            try:
                pred = session.decode(text)
            except ValueError as exc:
                logger.warning("decode failed for one session: %s", exc)
                out.append(exc)
                continue
            pred.timings = {"batch_size": float(len(requests)), "queue_wait_ms": (t0 - submitted_at) * 1000.0, **timings}
            out.append(pred)
        logger.info("batch=%d total=%.0fms", len(requests), (time.monotonic() - t0) * 1000.0)
        return out

    async def predict(self, session: NavAgent) -> Prediction:
        """Batched inference on the session's current buffer. Raises ``ValueError`` when this
        session's model output is not a well-formed action."""
        if session._buffer_len == 0:
            raise RuntimeError("predict called with an empty observation buffer")
        t0 = time.monotonic()
        result = await self.scheduler.submit((session, t0))
        if isinstance(result, Exception):
            raise result
        result.latency_ms = (time.monotonic() - t0) * 1000.0
        return result
