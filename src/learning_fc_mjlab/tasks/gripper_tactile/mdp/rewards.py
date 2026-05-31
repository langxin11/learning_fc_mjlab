"""Reward and termination-adjacent helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..constants import OV_MAX, Q_MAX, V_MAX
from .observations import force_control_state

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def force_tracking_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
    """力跟踪奖励：1 - 2*tanh(|fgoal-f|/fgoal)，仅接触后生效。"""
    state = force_control_state(env)
    had = torch.all(state["had_contact"], dim=1)
    ferr = torch.mean(torch.abs(state["force_delta"]), dim=1) / torch.clamp(
        state["goal"], min=1e-6
    )
    reward = 1.0 - (2.0 * torch.tanh(ferr))
    reward[~had] = 0.0
    return reward


def contact_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
    """接触奖励：双侧手指平均接触状态。"""
    return torch.mean(
        force_control_state(env)["in_contact"].to(torch.float32), dim=1
    )


def object_motion_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
    """物体位移惩罚：物体 y 速度超过 OV_MAX 时返回 1，否则 0。"""
    vy = torch.abs(force_control_state(env)["object_vy"])
    return (vy > OV_MAX).to(torch.float32)


def action_change_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
    """动作平滑性惩罚：当前动作与上一动作差的 L1 范数。"""
    prev_action = getattr(env.action_manager, "prev_action", None)
    if prev_action is None:
        prev_action = torch.zeros_like(env.action_manager.action)
    return torch.sum(torch.abs(env.action_manager.action - prev_action), dim=1)


def object_proximity_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
    """物体接近奖励：基于手指到物体距离的启发式奖励。"""
    state = force_control_state(env)
    q = state["joint_pos_raw"]
    oy_t = state["object_y"]
    wo = state["wo"]
    had_contact = state["had_contact"]
    d_o = Q_MAX - (wo - torch.abs(state["oy"]))

    def _doi(qval: torch.Tensor, sign: int) -> torch.Tensor:
        d = torch.where(
            torch.sign(oy_t) == sign, torch.abs(oy_t) + wo, wo - torch.abs(oy_t)
        )
        return 1.0 - torch.clamp(qval - d, min=0.0) / torch.clamp(d_o, min=1e-6)

    prox_left = _doi(q[:, 0], -1)
    prox_right = _doi(q[:, 1], 1)
    prox = torch.stack([prox_left, prox_right], dim=1)
    mask = ~had_contact
    denom = torch.clamp(mask.sum(dim=1), min=1)
    summed = (prox * mask.to(torch.float32)).sum(dim=1)
    return torch.where(
        mask.any(dim=1), summed / denom, torch.zeros_like(summed)
    )


def joint_velocity_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
    """关节速度惩罚：归一化速度的 L1 范数（当前未启用）。"""
    qdot = force_control_state(env)["joint_vel_raw"]
    vnorm = torch.clamp(torch.abs(qdot), 0.0, V_MAX) / V_MAX
    return torch.sum(vnorm, dim=1)


def all_sub_rewards(env: ManagerBasedRlEnv) -> dict[str, torch.Tensor]:
    """Return all sub-reward components for per-step diagnostic logging."""
    return {
        "force_tracking": force_tracking_reward(env),
        "contact": contact_reward(env),
        "object_proximity": object_proximity_reward(env),
        "object_motion": object_motion_penalty(env),
        "action_change": action_change_penalty(env),
    }
