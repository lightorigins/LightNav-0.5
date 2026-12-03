"""Habitat evaluation runner: drive a remote Habitat env with the velocity policy.

Flow: build the agent -> connect to the env server -> loop over episodes (``reset`` ->
per-step ``policy.act`` -> ``env.step``) -> append one result dict per episode to
``<output_dir>/results.jsonl`` -> print/write the VLN-CE or ObjectNav summary. Decoding
is greedy.

The env, policy and agent constructors can be injected so the loop can be exercised
without a GPU or model.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from lightnav.agent import NavAgent, build_agent
from lightnav.habitat.policy import HabitatVelocityPolicy, extract_instruction
from lightnav.habitat.results import make_json_safe, print_objectnav_summary, print_vlnce_summary

logger = logging.getLogger(__name__)


@dataclass
class HabitatEvalConfig:
    """Settings for one evaluation run (mirrored by the ``lightnav-eval-habitat`` CLI)."""

    model_path: str
    server: str = "tcp://localhost:5555"
    backend: str = "vllm_local"
    episodes: int = -1  # <= 0: full split, stop at the first repeated episode key
    max_steps: int = 500
    # Waypoints executed per inference: 1 re-plans after every env step, K > 1 runs the
    # chunk's first K steps open-loop before the model is queried again.
    exec_waypoints: int = 3
    # When the step budget is exhausted without the policy having stopped, send an explicit
    # STOP as the LAST action so Success/SPL are measured at the final pose instead of being
    # zeroed by the truncation. Off by default: a policy that never stops fails the episode.
    force_stop_at_max_steps: bool = False
    output_dir: str = "output/habitat_eval"
    languages: list[str] | None = None  # RxR only, e.g. ["en-US", "en-IN"]
    action_tokenizer: str | None = None  # RVQ bundle dir; None -> from the checkpoint
    # Robot body (dict); None -> the checkpoint's eval_config block. See lightnav.embodiment.
    embodiment: dict[str, Any] | None = None
    # Camera of the frames the env server sends (model name or dict); None -> pinhole.
    camera: Any = None
    camera_pixels: dict[str, Any] | None = None
    gpu_memory_utilization: float = 0.65
    max_model_len: int | None = None
    max_new_tokens: int = 64
    zmq_timeout_ms: int = 600000
    verbose: bool = False


def _default_agent_factory(cfg: HabitatEvalConfig) -> NavAgent:
    return build_agent(
        cfg.model_path,
        task="vlnce",
        backend=cfg.backend,
        action_tokenizer=cfg.action_tokenizer,
        embodiment=cfg.embodiment,
        camera_pixels=cfg.camera_pixels,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        max_model_len=cfg.max_model_len,
        max_new_tokens=cfg.max_new_tokens,
    )


def _default_env_factory(cfg: HabitatEvalConfig) -> Any:
    from lightnav.habitat.remote_env import RemoteEnvClient

    return RemoteEnvClient(cfg.server, timeout_ms=cfg.zmq_timeout_ms)


def build_velocity_policy(cfg: HabitatEvalConfig, agent: NavAgent, info: dict[str, Any]) -> HabitatVelocityPolicy:
    """Build the policy from the velocity-control settings the env reports on reset."""
    missing = [k for k in ("habitat_time_step", "lin_vel_range", "ang_vel_range") if k not in info]
    if missing:
        raise KeyError(f"Habitat env did not expose velocity-control config keys: {missing}")
    return HabitatVelocityPolicy(
        agent,
        dt=float(info["habitat_time_step"]),
        lin_vel_range=tuple(float(x) for x in info["lin_vel_range"]),
        ang_vel_range=tuple(float(x) for x in info["ang_vel_range"]),
        exec_waypoints=int(cfg.exec_waypoints),
        embodiment=cfg.embodiment,
        camera=cfg.camera if cfg.camera is not None else info.get("camera"),
    )


def _safe_scalar(value: Any, default: float = 0.0) -> float:
    if value is None:
        return float(default)
    if isinstance(value, (list, tuple)):
        return float(value[0]) if value else float(default)
    try:
        return float(value[0])
    except Exception:
        try:
            return float(value)
        except Exception:
            return float(default)


def _format_action(action: Any) -> str:
    if isinstance(action, dict):
        args = action.get("action_args", {}) or {}
        lin = float(args.get("linear_velocity", float("nan")))
        ang = float(args.get("angular_velocity", float("nan")))
        return f"VEL(lin={lin:+.2f},ang={ang:+.2f})"
    return str(action)


def run_habitat_eval(
    cfg: HabitatEvalConfig,
    *,
    env_factory: Callable[[HabitatEvalConfig], Any] | None = None,
    policy_factory: Callable[[HabitatEvalConfig, Any, dict], Any] | None = None,
    agent_factory: Callable[[HabitatEvalConfig], Any] | None = None,
) -> list[dict[str, Any]]:
    """Run the evaluation and return the per-episode result dicts.

    ``agent_factory(cfg) -> agent``, ``env_factory(cfg) -> env`` with
    ``reset()/step()/close()``, ``policy_factory(cfg, agent, info) -> policy`` with
    ``reset(obs)/act(obs, info)/get_info()``. Each defaults to the real one.
    """
    agent_factory = agent_factory or _default_agent_factory
    env_factory = env_factory or _default_env_factory
    policy_factory = policy_factory or build_velocity_policy

    output_dir = cfg.output_dir or "output/habitat_eval"
    os.makedirs(output_dir, exist_ok=True)
    results_jsonl = os.path.join(output_dir, "results.jsonl")

    agent = agent_factory(cfg)
    env = env_factory(cfg)

    sep = "=" * 60
    print(f"\n{sep}")
    print("Habitat Evaluation")
    print(sep)
    print(f"  Model:    {cfg.model_path}")
    print(f"  Server:   {cfg.server}")
    print(f"  Backend:  {cfg.backend}")
    print(f"  Episodes: {cfg.episodes if cfg.episodes > 0 else 'full split'}")
    print(f"  Output:   {output_dir}")
    lang_filter = set(cfg.languages) if cfg.languages else None
    if lang_filter:
        print(f"  Language filter: {sorted(lang_filter)}")
    print(f"  Exec:     {cfg.exec_waypoints} waypoint(s) per inference")
    print(f"{sep}\n", flush=True)

    results: list[dict[str, Any]] = []
    skipped_lang = 0
    seen: set[tuple[Any, Any]] = set()
    n_run = 0
    policy = None
    start_time = time.time()

    try:
        while True:
            obs, info = env.reset()

            # (scene_id, episode_id): episode ids are scene-local in HM3D ObjectNav, so
            # a repeat of the pair (not the id alone) marks the env cycling back to the start.
            habitat_ep_id = info.get("episode_id", "")
            habitat_scene_id = info.get("scene_id", "")
            ep_key = (habitat_scene_id, habitat_ep_id)
            if ep_key in seen:
                print(f"Full split completed: {len(seen)} unique episodes seen.", flush=True)
                break
            seen.add(ep_key)

            # Language-filtered episodes are skipped without stepping and do not
            # count toward `episodes` or the episode counter.
            if lang_filter and info.get("language", "") not in lang_filter:
                skipped_lang += 1
                continue

            episode_id = f"episode_{n_run:03d}"
            print(
                f"Episode {n_run + 1} ({episode_id}) [{habitat_scene_id} / {habitat_ep_id}]...",
                flush=True,
            )

            instruction = extract_instruction(obs)
            if policy is None:
                policy = policy_factory(cfg, agent, info)
            policy.reset(obs)

            final_success: Any = False
            forced_stop_used = False
            min_distance_to_goal = float("inf")
            step = -1
            trajectory: list[tuple] = []
            for step in range(cfg.max_steps):
                if obs.get("rgb") is None:
                    break
                forced_stop = bool(
                    cfg.force_stop_at_max_steps
                    and step == cfg.max_steps - 1
                    and hasattr(policy, "stop_action")
                )
                if forced_stop:
                    # Step budget exhausted: end the episode with an explicit STOP.
                    action = policy.stop_action()
                    forced_stop_used = True
                else:
                    action = policy.act(obs, info)
                if cfg.verbose:
                    policy_info = policy.get_info() if hasattr(policy, "get_info") else {}
                    print(
                        f"    Step {step}: {_format_action(action)}"
                        f" raw={policy_info.get('raw_text', '')!r}"
                        f" sub_step={policy_info.get('exec_sub_step')}",
                        flush=True,
                    )
                obs, _reward, terminated, truncated, info = env.step(action)

                dtg = _safe_scalar(info.get("distance_to_goal"), default=float("inf"))
                if dtg < min_distance_to_goal:
                    min_distance_to_goal = dtg
                pos = obs.get("agent_position")
                if pos is not None:
                    heading = obs.get("agent_heading")
                    trajectory.append(
                        (
                            round(float(pos[0]), 3),
                            round(float(pos[1]), 3),
                            round(float(pos[2]), 3),
                            round(float(np.ravel(heading)[0]), 4) if heading is not None else 0.0,
                            round(dtg, 3) if dtg != float("inf") else -1.0,
                        )
                    )

                if terminated or truncated:
                    final_success = info.get("success", False)
                    break
            oracle_success_metric = info.get("oracle_success")
            if oracle_success_metric is None:
                fallback_success_distance = 0.1 if info.get("object_category") else 3.0
                oracle_success = min_distance_to_goal < fallback_success_distance
            else:
                oracle_success = _safe_scalar(oracle_success_metric) > 0.0

            result = {
                "episode_id": episode_id,
                "habitat_episode_id": habitat_ep_id,
                "raw_episode_id": str(info.get("raw_episode_id", "")),
                "scene_id": habitat_scene_id,
                "rollout_idx": 0,
                "success": final_success,
                "oracle_success": oracle_success,
                "collisions": int((info.get("collisions") or {}).get("count", 0) or 0),
                "spl": info.get("spl", 0.0),
                "ndtw": info.get("ndtw", 0.0),
                "soft_spl": float(info.get("soft_spl", 0.0)),
                "object_category": str(info.get("object_category", "")),
                "steps": step + 1,
                "final_distance": info.get("distance_to_goal", float("inf")),
                "min_distance": min_distance_to_goal,
                "instruction": instruction,
                "termination_reason": info.get("termination_reason", "unknown"),
                "forced_stop": forced_stop_used,
                "termination_details": info.get("termination_details", {}),
            }
            results.append(result)
            with open(results_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(make_json_safe(result)) + "\n")
                f.flush()
                os.fsync(f.fileno())
            with open(os.path.join(output_dir, "trajectories.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"episode_id": episode_id, "trajectory": trajectory}) + "\n")

            status = "OK" if result["success"] else "FAIL"
            print(
                f"  [{status}] success={bool(result['success'])}, "
                f"oracle={'True' if oracle_success else 'False'}, "
                f"min_dist={min_distance_to_goal:.2f}m, "
                f"steps={result['steps']}, "
                f"dist={float(result['final_distance']):.2f}m, "
                f"SPL={float(result['spl']):.3f}, "
                f"NDTW={float(result['ndtw']):.3f}",
                flush=True,
            )

            n_run += 1
            if cfg.episodes > 0 and n_run >= cfg.episodes:
                print(f"Reached --episodes {cfg.episodes}.", flush=True)
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        env.close()

    elapsed = time.time() - start_time
    if skipped_lang > 0:
        print(f"\nSkipped {skipped_lang} episodes due to language filter.")

    extra_info = {"model": cfg.model_path, "backend": cfg.backend}
    if any(r.get("object_category") for r in results):
        print_objectnav_summary(results, elapsed, output_dir, extra_info=extra_info)
    else:
        print_vlnce_summary(results, elapsed, output_dir, extra_info=extra_info)
    return results
