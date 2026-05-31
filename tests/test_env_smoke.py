from __future__ import annotations

import pytest
import torch

pytest.importorskip("mjlab")

from learning_fc_mjlab import make_env


def test_env_reset_and_step_cpu():
    env = make_env(play=True, device="cpu")
    observations, _ = env.reset()
    assert "actor" in observations
    actor_obs = observations["actor"]
    assert actor_obs.shape[0] == env.num_envs
    assert actor_obs.shape[1] == 42

    action = torch.zeros(
        (env.num_envs, env.action_manager.total_action_dim), device=env.device
    )
    observations, reward, terminated, truncated, _ = env.step(action)
    assert observations["actor"].shape[0] == env.num_envs
    assert observations["actor"].shape[1] == 42
    assert reward.shape[0] == env.num_envs
    assert terminated.shape[0] == env.num_envs
    assert truncated.shape[0] == env.num_envs
    env.close()


def test_train_env_logs_curriculum_aliases_on_reset():
    env = make_env(play=False, device="cpu", num_envs=2)
    _, extras = env.reset()
    log_keys = set(extras["log"].keys())

    assert "Curriculum/force_control/alpha" in log_keys
    assert "curriculum/alpha" in log_keys
    assert "curriculum/wo_min" in log_keys
    assert "curriculum/wo_max" in log_keys
    assert "curriculum/oy_min" in log_keys
    assert "curriculum/oy_max" in log_keys
    env.close()
