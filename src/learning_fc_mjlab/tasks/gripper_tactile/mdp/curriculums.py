"""Curriculum terms for the force-control task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..constants import (
    ACTION_PENALTY_WEIGHT,
    ACTION_PENALTY_WEIGHT_FINAL,
    CURRICULUM_OY_RANGE_FINAL,
    CURRICULUM_OY_RANGE_INITIAL,
    CURRICULUM_STOP_FRACTION,
    CURRICULUM_TOTAL_ENV_SAMPLES,
    CURRICULUM_WO_RANGE_FINAL,
    CURRICULUM_WO_RANGE_INITIAL,
    FORCE_REWARD_WEIGHT,
    FORCE_REWARD_WEIGHT_FINAL,
    OBJ_PENALTY_WEIGHT,
    OBJ_PENALTY_WEIGHT_FINAL,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.curriculum_manager import CurriculumTermCfg


def _lerp(alpha: float, start: float, stop: float) -> float:
    return start + alpha * (stop - start)


class force_control_curriculum:
    """Match the main legacy training curriculum with linear schedules."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv) -> None:
        """初始化 curriculum：缓存需要修改的奖励项和事件项配置引用。

        Args:
            cfg: mjlab 的 CurriculumTermCfg 实例。
            env: ManagerBasedRlEnv 环境实例。
        """
        del cfg
        self._force_tracking_cfg = env.reward_manager.get_term_cfg(
            "force_tracking"
        )
        self._object_motion_cfg = env.reward_manager.get_term_cfg(
            "object_motion"
        )
        self._action_change_cfg = env.reward_manager.get_term_cfg(
            "action_change"
        )
        self._reset_scene_cfg = env.event_manager.get_term_cfg("reset_scene")

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | slice | None,
    ) -> dict[str, torch.Tensor]:
        """每步执行：根据训练进度线性调整奖励权重和域随机化范围。

        Args:
            env: ManagerBasedRlEnv 环境实例。
            env_ids: 需要更新的环境 ID（未使用，因所有 env 共享同一 schedule）。

        Returns:
            包含当前 curriculum 状态标量的字典，用于日志记录。
        """
        del env_ids
        total_samples = int(env.common_step_counter * env.num_envs)
        stop_sample = int(
            CURRICULUM_STOP_FRACTION * CURRICULUM_TOTAL_ENV_SAMPLES
        )
        alpha = (
            0.0 if stop_sample <= 0 else min(total_samples / stop_sample, 1.0)
        )

        force_weight = _lerp(
            alpha, FORCE_REWARD_WEIGHT, FORCE_REWARD_WEIGHT_FINAL
        )
        object_motion_weight = _lerp(
            alpha, OBJ_PENALTY_WEIGHT, OBJ_PENALTY_WEIGHT_FINAL
        )
        action_change_weight = _lerp(
            alpha, ACTION_PENALTY_WEIGHT, ACTION_PENALTY_WEIGHT_FINAL
        )
        wo_range = (
            _lerp(
                alpha,
                CURRICULUM_WO_RANGE_INITIAL[0],
                CURRICULUM_WO_RANGE_FINAL[0],
            ),
            _lerp(
                alpha,
                CURRICULUM_WO_RANGE_INITIAL[1],
                CURRICULUM_WO_RANGE_FINAL[1],
            ),
        )
        oy_range = (
            _lerp(
                alpha,
                CURRICULUM_OY_RANGE_INITIAL[0],
                CURRICULUM_OY_RANGE_FINAL[0],
            ),
            _lerp(
                alpha,
                CURRICULUM_OY_RANGE_INITIAL[1],
                CURRICULUM_OY_RANGE_FINAL[1],
            ),
        )

        self._force_tracking_cfg.weight = force_weight
        self._object_motion_cfg.weight = object_motion_weight
        self._action_change_cfg.weight = action_change_weight
        self._reset_scene_cfg.params["wo_range"] = wo_range
        self._reset_scene_cfg.params["oy_range"] = oy_range

        state = {
            "alpha": torch.tensor(alpha),
            "total_samples": torch.tensor(total_samples),
            "force_tracking_weight": torch.tensor(force_weight),
            "object_motion_weight": torch.tensor(object_motion_weight),
            "action_change_weight": torch.tensor(action_change_weight),
            "wo_min": torch.tensor(wo_range[0]),
            "wo_max": torch.tensor(wo_range[1]),
            "oy_min": torch.tensor(oy_range[0]),
            "oy_max": torch.tensor(oy_range[1]),
        }
        env.extras["log"].update(
            {f"curriculum/{key}": value for key, value in state.items()}
        )
        return state
