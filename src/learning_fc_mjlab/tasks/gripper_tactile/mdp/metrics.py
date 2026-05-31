"""Metric terms for wandb and local summaries."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .observations import force_control_state

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def force_tracking_error(env: ManagerBasedRlEnv) -> torch.Tensor:
    """力跟踪误差：双侧力误差绝对值的均值。"""
    return torch.mean(torch.abs(force_control_state(env)["force_delta"]), dim=1)


def closure_success(env: ManagerBasedRlEnv) -> torch.Tensor:
    """闭合成功率：双侧手指是否均已接触。"""
    return torch.all(force_control_state(env)["had_contact"], dim=1).to(
        torch.float32
    )


def object_displacement(env: ManagerBasedRlEnv) -> torch.Tensor:
    """物体位移：当前 y 位置与起始 y 偏移的绝对差。"""
    state = force_control_state(env)
    return torch.abs(state["object_y"] - state["oy"])
