"""ForcePI 基线控制器测试。"""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("mjlab")

from mjlab.rl import RslRlVecEnvWrapper

from learning_fc_mjlab import TASK_ID, load_rl_cfg, make_env
from learning_fc_mjlab.baselines.force_pi import (
    BaselinePolicy,
    ForcePIController,
    rollout_policy,
)
from learning_fc_mjlab.tasks.gripper_tactile.mdp import observations as obs


class _DummyEnv:
    num_envs = 1
    device = "cpu"
    step_dt = 0.04


def test_force_pi_integrates_only_after_contact(monkeypatch):
    """接触前控制器应持续闭合，但不累积积分项。"""
    controller = ForcePIController(_DummyEnv())
    controller.joint_transition[:] = True

    def _state(_env):
        return {
            "force": torch.tensor([[0.2, 0.2]]),
            "goal": torch.tensor([0.6]),
            "in_contact": torch.tensor([[False, False]]),
            "had_contact": torch.tensor([[False, False]]),
            "joint_pos_raw": torch.tensor([[0.03, 0.03]]),
        }

    monkeypatch.setattr(obs, "force_control_state", _state)

    action = controller(torch.zeros((1, 42)))

    assert torch.allclose(action, torch.full((1, 2), -1.0))
    assert torch.allclose(controller.error_integral, torch.zeros((1, 2)))


def test_force_pi_skips_integrator_windup_when_saturated(monkeypatch):
    """输出饱和时，控制器不应继续增长积分项。"""
    controller = ForcePIController(_DummyEnv())
    controller.joint_transition[:] = True

    def _state(_env):
        return {
            "force": torch.tensor([[0.0, 0.0]]),
            "goal": torch.tensor([10.0]),
            "in_contact": torch.tensor([[True, True]]),
            "had_contact": torch.tensor([[True, True]]),
            "joint_pos_raw": torch.tensor([[0.02, 0.02]]),
        }

    monkeypatch.setattr(obs, "force_control_state", _state)

    action = controller(torch.zeros((1, 42)))

    assert torch.allclose(action, torch.full((1, 2), -1.0))
    assert torch.allclose(controller.error_integral, torch.zeros((1, 2)))


def test_force_pi_holds_contacted_finger_while_closing_other(monkeypatch):
    """已接触的一侧应停止继续挤压。"""
    controller = ForcePIController(_DummyEnv())
    controller.joint_transition[:] = True

    def _state(_env):
        return {
            "force": torch.tensor([[0.4, 0.0]]),
            "goal": torch.tensor([0.6]),
            "in_contact": torch.tensor([[True, False]]),
            "had_contact": torch.tensor([[True, False]]),
            "joint_pos_raw": torch.tensor([[0.025, 0.03]]),
        }

    monkeypatch.setattr(obs, "force_control_state", _state)

    action = controller(torch.zeros((1, 42)))

    assert torch.allclose(action, torch.tensor([[0.0, -1.0]]))


def test_force_pi_controls_fingers_independently_after_contact(monkeypatch):
    """控制器应能做到一侧闭合、另一侧张开。"""
    controller = ForcePIController(_DummyEnv())
    controller.joint_transition[:] = True

    def _state(_env):
        return {
            "force": torch.tensor([[0.2, 0.9]]),
            "goal": torch.tensor([0.6]),
            "in_contact": torch.tensor([[True, True]]),
            "had_contact": torch.tensor([[True, True]]),
            "joint_pos_raw": torch.tensor([[0.028, 0.021]]),
        }

    monkeypatch.setattr(obs, "force_control_state", _state)

    action = controller(torch.zeros((1, 42)))

    assert action[0, 0] < 0.0
    assert action[0, 1] > 0.0


def test_force_pi_updates_stiffness_estimate_after_stable_contact(monkeypatch):
    """当闭合动作确实抬高力值时，控制器应提升 `k_hat`。"""
    controller = ForcePIController(
        _DummyEnv(),
        stiffness=160.0,
        stiffness_alpha=0.5,
        contact_stable_steps=1,
    )
    controller.joint_transition[:] = True

    states = [
        {
            "force": torch.tensor([[0.20, 0.20]]),
            "goal": torch.tensor([0.6]),
            "in_contact": torch.tensor([[True, True]]),
            "had_contact": torch.tensor([[True, True]]),
            "joint_pos_raw": torch.tensor([[0.030, 0.030]]),
        },
        {
            "force": torch.tensor([[0.44, 0.30]]),
            "goal": torch.tensor([0.6]),
            "in_contact": torch.tensor([[True, True]]),
            "had_contact": torch.tensor([[True, True]]),
            "joint_pos_raw": torch.tensor([[0.029, 0.0295]]),
        },
    ]
    idx = {"value": 0}

    def _state(_env):
        return states[idx["value"]]

    monkeypatch.setattr(obs, "force_control_state", _state)

    controller(torch.zeros((1, 42)))
    idx["value"] = 1
    controller(torch.zeros((1, 42)))

    assert torch.all(controller.stiffness_hat > 160.0)


def test_force_pi_rollout_cpu():
    """基线 rollout 应该可以在 CPU 上端到端运行。"""
    env = make_env(play=True, device="cpu")
    controller = ForcePIController(env)
    metrics = rollout_policy(env, controller, episodes=1)
    assert "episode_return_mean" in metrics
    assert "force_error_mean" in metrics
    env.close()


def test_baseline_policy_matches_rl_action_shape():
    """包装后的 baseline 输出形状应与 RL actor 一致。"""
    env = make_env(play=True, device="cpu")
    agent_cfg = load_rl_cfg(TASK_ID)
    wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    actor_obs = wrapped_env.get_observations()["actor"]
    policy = BaselinePolicy(wrapped_env)

    action = policy(actor_obs)

    assert tuple(action.shape) == tuple(
        wrapped_env.unwrapped.action_space.shape
    )
    wrapped_env.close()
