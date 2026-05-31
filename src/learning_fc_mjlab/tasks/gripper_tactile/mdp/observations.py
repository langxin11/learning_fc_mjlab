"""Observations and shared state helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..constants import NOISE_F, NOISE_Q, Q_MAX, V_MAX, WO_RANGE

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _ensure_buffers(env: ManagerBasedRlEnv) -> None:
    num_envs = env.num_envs
    device = env.device
    if not hasattr(env, "_lfc_goal"):
        env._lfc_goal = torch.zeros(num_envs, device=device)
    if not hasattr(env, "_lfc_force_scale"):
        env._lfc_force_scale = torch.ones(num_envs, device=device)
    if not hasattr(env, "_lfc_wo"):
        env._lfc_wo = torch.full((num_envs,), WO_RANGE[0], device=device)
    if not hasattr(env, "_lfc_oy"):
        env._lfc_oy = torch.zeros(num_envs, device=device)
    if not hasattr(env, "_lfc_had_contact"):
        env._lfc_had_contact = torch.zeros(
            (num_envs, 2), device=device, dtype=torch.bool
        )
    if not hasattr(env, "_lfc_prev_obj_y"):
        env._lfc_prev_obj_y = torch.zeros(num_envs, device=device)
    if not hasattr(env, "_lfc_cache_step"):
        env._lfc_cache_step = -1
    if not hasattr(env, "_lfc_force"):
        env._lfc_force = torch.zeros((num_envs, 2), device=device)
    if not hasattr(env, "_lfc_force_delta"):
        env._lfc_force_delta = torch.zeros((num_envs, 2), device=device)
    if not hasattr(env, "_lfc_in_contact"):
        env._lfc_in_contact = torch.zeros(
            (num_envs, 2), device=device, dtype=torch.bool
        )
    if not hasattr(env, "_lfc_obj_vy"):
        env._lfc_obj_vy = torch.zeros(num_envs, device=device)
    if not hasattr(env, "_lfc_joint_pos"):
        env._lfc_joint_pos = torch.zeros((num_envs, 2), device=device)
    if not hasattr(env, "_lfc_joint_vel"):
        env._lfc_joint_vel = torch.zeros((num_envs, 2), device=device)
    if not hasattr(env, "_lfc_object_y"):
        env._lfc_object_y = torch.zeros(num_envs, device=device)


def _rescale(x: torch.Tensor, low: float, high: float) -> torch.Tensor:
    x = torch.clamp(x, min=low, max=high)
    return (((x - low) * 2.0) / (high - low)) - 1.0


def _interp(v: torch.Tensor, interval: tuple[float, float]) -> torch.Tensor:
    return interval[0] + v * (interval[1] - interval[0])


def force_control_state(env: ManagerBasedRlEnv) -> dict[str, torch.Tensor]:
    """Return cached per-step force-control state, refreshing on demand."""
    _ensure_buffers(env)
    step = int(env.common_step_counter)
    if env._lfc_cache_step == step:
        return {
            "goal": env._lfc_goal,
            "force": env._lfc_force,
            "force_delta": env._lfc_force_delta,
            "in_contact": env._lfc_in_contact,
            "had_contact": env._lfc_had_contact,
            "joint_pos_raw": env._lfc_joint_pos,
            "joint_vel_raw": env._lfc_joint_vel,
            "object_y": env._lfc_object_y,
            "object_vy": env._lfc_obj_vy,
            "wo": env._lfc_wo,
            "oy": env._lfc_oy,
        }

    left = env.scene["left_pad_contacts"].data
    right = env.scene["right_pad_contacts"].data
    # 每个 pad 的接触力取模长 ‖f‖，再跨 pad 求和。
    # 先 norm 再 sum 避免不同方向力矢量相加时互相抵消。
    force = torch.stack(
        [left.force.norm(dim=-1).sum(dim=1), right.force.norm(dim=-1).sum(dim=1)],
        dim=1,
    )  # [B, 2]
    force = force * env._lfc_force_scale.unsqueeze(-1)
    force = force + torch.randn_like(force) * NOISE_F

    in_contact = torch.stack(
        [
            left.found.sum(dim=1) > 0,
            right.found.sum(dim=1) > 0,
        ],
        dim=1,
    )
    env._lfc_had_contact |= in_contact

    object_y = env.scene["object"].data.root_link_pos_w[:, 1]
    env._lfc_obj_vy = object_y - env._lfc_prev_obj_y
    env._lfc_prev_obj_y = object_y.clone()
    env._lfc_object_y = object_y
    env._lfc_joint_pos = (
        env.scene["robot"].data.joint_pos[:, :2]
        + torch.randn((env.num_envs, 2), device=env.device) * NOISE_Q
    )
    env._lfc_joint_vel = env.scene["robot"].data.joint_vel[:, :2]

    env._lfc_force = force
    env._lfc_in_contact = in_contact
    env._lfc_force_delta = env._lfc_goal.unsqueeze(-1) - force
    env._lfc_cache_step = step

    return {
        "goal": env._lfc_goal,
        "force": env._lfc_force,
        "force_delta": env._lfc_force_delta,
        "in_contact": env._lfc_in_contact,
        "had_contact": env._lfc_had_contact,
        "joint_pos_raw": env._lfc_joint_pos,
        "joint_vel_raw": env._lfc_joint_vel,
        "object_y": env._lfc_object_y,
        "object_vy": env._lfc_obj_vy,
        "wo": env._lfc_wo,
        "oy": env._lfc_oy,
    }


def joint_pos(env: ManagerBasedRlEnv) -> torch.Tensor:
    """关节位置，归一化到 [-1, 1]。"""
    state = force_control_state(env)
    return _rescale(state["joint_pos_raw"], 0.0, Q_MAX)


def joint_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
    """关节速度，归一化到 [-1, 1]。"""
    state = force_control_state(env)
    return _rescale(state["joint_vel_raw"], -V_MAX, V_MAX)


def force(env: ManagerBasedRlEnv) -> torch.Tensor:
    """接触力（原始值，未经归一化）。"""
    return force_control_state(env)["force"]


def force_delta(env: ManagerBasedRlEnv) -> torch.Tensor:
    """力误差 = 目标力 - 当前力（原始值）。"""
    return force_control_state(env)["force_delta"]


def in_contact(env: ManagerBasedRlEnv) -> torch.Tensor:
    """当前是否接触（二值，转为 float）。"""
    return force_control_state(env)["in_contact"].to(torch.float32)


def had_contact(env: ManagerBasedRlEnv) -> torch.Tensor:
    """是否曾经接触过（二值，转为 float）。"""
    return force_control_state(env)["had_contact"].to(torch.float32)


def action(env: ManagerBasedRlEnv) -> torch.Tensor:
    """上一帧执行的动作。"""
    return env.action_manager.action


def object_velocity(env: ManagerBasedRlEnv) -> torch.Tensor:
    """物体 y 方向速度（标量，转为一维张量）。"""
    return force_control_state(env)["object_vy"].unsqueeze(-1)


def actor_state(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Return the single-frame actor observation vector."""
    return torch.cat(
        [
            joint_pos(env),
            joint_vel(env),
            force(env),
            force_delta(env),
            in_contact(env),
            had_contact(env),
            action(env),
        ],
        dim=-1,
    )


def critic_state(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Return the single-frame critic observation vector."""
    return torch.cat(
        [
            joint_pos(env),
            joint_vel(env),
            force(env),
            force_delta(env),
            in_contact(env),
            had_contact(env),
            action(env),
            object_velocity(env),
        ],
        dim=-1,
    )
