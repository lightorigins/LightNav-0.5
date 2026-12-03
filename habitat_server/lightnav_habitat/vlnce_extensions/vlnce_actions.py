"""Collision reporting for the ``velocity_control`` action.

habitat-lab's ``VelocityAction`` computes ``collided`` (the navmesh filter moved the agent
less than the integrator asked for) and stores it in ``sim._prev_sim_obs``; it returns None,
so ``EmbodiedTask.step`` falls through to ``sim.step(None)``, which overwrites
``_prev_sim_obs`` before any measure can read the flag. The action subclass keeps it.
"""

from __future__ import annotations

from typing import Any

from habitat.core.embodied_task import Measure
from habitat.core.registry import registry
from habitat.tasks.nav.nav import VelocityAction


@registry.register_task_action
class VelocityControlWithCollision(VelocityAction):
    """``VelocityAction`` that remembers whether its last step collided."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.last_collided = False

    def reset(self, *args: Any, **kwargs: Any) -> None:
        self.last_collided = False
        super().reset(*args, **kwargs)

    def step(self, *args: Any, **kwargs: Any):
        out = super().step(*args, **kwargs)
        prev = getattr(self._sim, "_prev_sim_obs", None)
        self.last_collided = bool(prev.get("collided", False)) if isinstance(prev, dict) else False
        return out


@registry.register_measure
class VelocityCollisions(Measure):
    """``collisions`` = ``{"count", "is_collision"}``, same shape as habitat's Collisions.

    With ``allow_sliding: true`` scraping along a wall counts on every step, so ``count`` is
    "steps in contact", not "number of crashes".
    """

    cls_uuid: str = "collisions"

    def __init__(self, sim=None, config=None, *args: Any, **kwargs: Any) -> None:
        self._sim = sim
        self._config = config
        super().__init__()

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def reset_metric(self, episode, *args: Any, **kwargs: Any) -> None:
        self._metric = {"count": 0, "is_collision": False}

    def update_metric(self, episode, action, task=None, *args: Any, **kwargs: Any) -> None:
        collided = False
        actions = getattr(task, "actions", None) if task is not None else None
        if isinstance(actions, dict):
            for act in actions.values():
                if isinstance(act, VelocityControlWithCollision):
                    collided = bool(act.last_collided)
                    break
        if not collided:
            prev = getattr(self._sim, "_prev_sim_obs", None)
            collided = bool(prev.get("collided", False)) if isinstance(prev, dict) else False
        self._metric["is_collision"] = collided
        if collided:
            self._metric["count"] += 1
