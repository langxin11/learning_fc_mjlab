from __future__ import annotations

import learning_fc_mjlab
from learning_fc_mjlab import load_env_cfg


def test_task_id_registered():
    assert learning_fc_mjlab.TASK_ID == "Mjlab-Gripper-Tactile-v0"


def test_train_env_enables_curriculum_and_frame_stack():
    cfg = load_env_cfg(play=False)
    assert "force_control" in cfg.curriculum
    assert cfg.observations["actor"].terms["state"].history_length == 3


def test_play_env_uses_final_ranges_without_curriculum():
    cfg = load_env_cfg(play=True)
    assert cfg.curriculum == {}
    assert cfg.events["reset_scene"].params["wo_range"] == (0.015, 0.035)
    assert cfg.events["reset_scene"].params["oy_range"] == (-0.04, 0.04)
