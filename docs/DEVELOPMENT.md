# Development

```bash
pip install -e ".[test]"
make check                 # ruff check .
make test                  # pytest -m "not gpu"
```

The test suite is CPU-only and hermetic: RVQ bundles are synthesized into temporary
directories and the engine is a fake, so no checkpoint, GPU or network is involved. It
covers token decoding and the robot-body prior, cameras and multiview stitching, the sample
builders and SlowFast layout, the micro-batch scheduler, the WebSocket protocol (over a
loopback socket), the Habitat client loop and the EVT-Bench client. `async def` tests are
run by a hook in `tests/conftest.py`.

- **vLLM version.** `inference/vllm_utils.py` patches internals of vLLM 0.19.x; a runtime
  guard refuses other versions.
- **`hf` attention.** `sdpa` by default; `LIGHTNAV_ATTN=flash_attention_2` selects
  FlashAttention.

## GPU smoke test

`scripts/smoke_gpu.sh` runs every real-hardware path once at minimal scale and prints a
PASS / FAIL / SKIP table: `lightnav-predict` on both backends, `lightnav-serve` with
`lightnav-ws-client`, one Habitat episode (when `BENCH` is set) and one EVT-Bench shard
(when `EVT_BENCH_REPO` is set and `TASK=tracking`).

```bash
MODEL_PATH=/path/to/checkpoint BENCH=r2r bash scripts/smoke_gpu.sh
```
