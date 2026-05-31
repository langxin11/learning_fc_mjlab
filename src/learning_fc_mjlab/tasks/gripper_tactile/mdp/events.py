"""Reset and domain-randomization events."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.dr.geom import _recompute_geom_bounds
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers.event_manager import requires_model_fields

from ..constants import (
    FGOAL_RANGE,
    KAPPA_RANGE,
    M_RANGE,
    OBJECT_GEOM_CFG,
    OBJECT_HALF_HEIGHT,
    Q_MAX,
    ROBOT_ACTUATOR_CFG,
    SOLIMP_HARD,
    SOLIMP_SOFT,
    SOLREF_HARD,
    SOLREF_SOFT,
    WO_RANGE,
    XI_MAX,
)
from .observations import _ensure_buffers

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@requires_model_fields(
    "geom_size", "geom_rbound", "geom_aabb", "geom_solref", "geom_solimp"
)
def reset_gripper_tactile_scene(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    wo_range: tuple[float, float] = WO_RANGE,
    oy_range: tuple[float, float] | None = None,
) -> None:
    """Reset joint state, object state, goal, and per-env contact parameters."""
    reset_scene_to_default(env, env_ids)
    _ensure_buffers(env)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)

    n = len(env_ids)
    wo = torch.empty(n, device=env.device).uniform_(*wo_range)
    kappa = torch.empty(n, device=env.device).uniform_(*KAPPA_RANGE)
    fgoal = torch.empty(n, device=env.device).uniform_(*FGOAL_RANGE)

    oy_q_const = (0.97 * Q_MAX) - wo
    oy_xi_const = wo - (2.0 * XI_MAX)
    oy_max = torch.minimum(oy_q_const, oy_xi_const)
    if oy_range is None:
        oy = ((2.0 * torch.rand(n, device=env.device)) - 1.0) * oy_max
    else:
        oy_low = torch.clamp(
            torch.full((n,), oy_range[0], device=env.device),
            min=-oy_max,
            max=oy_max,
        )
        oy_high = torch.clamp(
            torch.full((n,), oy_range[1], device=env.device),
            min=-oy_max,
            max=oy_max,
        )
        oy_bounds = torch.stack(
            [
                torch.minimum(oy_low, oy_high),
                torch.maximum(oy_low, oy_high),
            ],
            dim=-1,
        )
        oy = oy_bounds[:, 0] + torch.rand(n, device=env.device) * (
            oy_bounds[:, 1] - oy_bounds[:, 0]
        )

    env._lfc_goal[env_ids] = fgoal
    env._lfc_wo[env_ids] = wo
    env._lfc_oy[env_ids] = oy
    env._lfc_force_scale[env_ids] = M_RANGE[0] + (1.0 - kappa) * (
        M_RANGE[1] - M_RANGE[0]
    )
    env._lfc_had_contact[env_ids] = False
    env._lfc_prev_obj_y[env_ids] = oy
    env._lfc_cache_step = -1

    geom_ids = torch.as_tensor(
        env.scene["object"].indexing.geom_ids,
        device=env.device,
        dtype=torch.int,
    )
    env_grid, geom_grid = torch.meshgrid(env_ids, geom_ids, indexing="ij")
    env.sim.model.geom_size[env_grid, geom_grid, 0] = wo.unsqueeze(-1)
    env.sim.model.geom_size[env_grid, geom_grid, 1] = OBJECT_HALF_HEIGHT
    _recompute_geom_bounds(env, env_ids, OBJECT_GEOM_CFG)

    soft = kappa.unsqueeze(-1)
    hard = 1.0 - soft
    solref = hard * torch.tensor(
        SOLREF_HARD, device=env.device
    ) + soft * torch.tensor(SOLREF_SOFT, device=env.device)
    solimp = hard * torch.tensor(
        SOLIMP_HARD, device=env.device
    ) + soft * torch.tensor(SOLIMP_SOFT, device=env.device)
    env.sim.model.geom_solref[env_grid, geom_grid, :] = solref[:, None, :]
    env.sim.model.geom_solimp[env_grid, geom_grid, :] = solimp[:, None, :]

    object_root_state = torch.zeros((n, 13), device=env.device)
    object_root_state[:, 1] = oy
    object_root_state[:, 2] = 0.05
    object_root_state[:, 3] = 1.0
    env.scene["object"].write_root_state_to_sim(
        object_root_state, env_ids=env_ids
    )
    env._lfc_object_y[env_ids] = oy

    joint_pos = torch.full((n, 2), Q_MAX, device=env.device)
    joint_vel = torch.zeros((n, 2), device=env.device)
    env.scene["robot"].write_joint_state_to_sim(
        joint_pos, joint_vel, env_ids=env_ids
    )
    env._lfc_joint_pos[env_ids] = joint_pos
    env._lfc_joint_vel[env_ids] = joint_vel


def randomize_robot_pd_gains(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg=ROBOT_ACTUATOR_CFG,
) -> None:
    """Randomize actuator gains around their defaults."""
    dr.pd_gains(
        env,
        env_ids,
        kp_range=(0.9, 1.1),
        kd_range=(0.85, 1.15),
        asset_cfg=asset_cfg,
        distribution="uniform",
        operation="scale",
    )


def randomize_robot_effort_limits(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg=ROBOT_ACTUATOR_CFG,
) -> None:
    """Randomize actuator effort limits around their defaults."""
    dr.effort_limits(
        env,
        env_ids,
        effort_limit_range=(0.8, 1.1),
        asset_cfg=asset_cfg,
        distribution="uniform",
        operation="scale",
    )
