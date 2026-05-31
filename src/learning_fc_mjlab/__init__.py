"""learning_fc_mjlab task package."""

from __future__ import annotations

import os

import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import (
    list_tasks,
    load_env_cfg as _load_env_cfg,
    load_rl_cfg,
    load_runner_cls,
    register_mjlab_task,
)

from .tasks.gripper_tactile.constants import TASK_ID
from .tasks.gripper_tactile.env_cfgs import make_gripper_tactile_env_cfg
from .tasks.gripper_tactile.rl_cfg import gripper_tactile_ppo_runner_cfg

if cache_dir := os.environ.get("WARP_CACHE_DIR"):
    wp.config.kernel_cache_dir = cache_dir

if TASK_ID not in list_tasks():
    register_mjlab_task(
        task_id=TASK_ID,
        env_cfg=make_gripper_tactile_env_cfg(play=False),
        play_env_cfg=make_gripper_tactile_env_cfg(play=True),
        rl_cfg=gripper_tactile_ppo_runner_cfg(),
        runner_cls=None,
    )


def load_env_cfg(task_id: str = TASK_ID, *, play: bool = False):
    """Return a deep-copied env cfg from the mjlab registry."""
    return _load_env_cfg(task_id, play=play)


def make_env(
    *,
    play: bool = False,
    device: str = "cpu",
    render_mode: str | None = None,
    num_envs: int | None = None,
    auto_reset: bool | None = None,
) -> ManagerBasedRlEnv:
    """Instantiate the registered environment without CLI overrides."""
    env_cfg = load_env_cfg(TASK_ID, play=play)
    if num_envs is not None:
        env_cfg.scene.num_envs = num_envs
    if auto_reset is not None:
        env_cfg.auto_reset = auto_reset
    return ManagerBasedRlEnv(env_cfg, device=device, render_mode=render_mode)


__all__ = [
    "TASK_ID",
    "load_env_cfg",
    "load_rl_cfg",
    "load_runner_cls",
    "make_env",
]
