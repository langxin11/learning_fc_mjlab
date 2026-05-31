"""Task constants and default hyperparameters."""

from __future__ import annotations

from mjlab.managers.scene_entity_config import SceneEntityCfg

TASK_ID = "Mjlab-Gripper-Tactile-v0"
ROBOT_ACTUATOR_NAMES = ("finger_left", "finger_right")
FRAME_STACK = 3
CURRICULUM_TOTAL_ENV_SAMPLES = 4_000_000
CURRICULUM_STOP_FRACTION = 0.75

TIMESTEP = 0.002
DECIMATION = 20
STEP_DT = TIMESTEP * DECIMATION
EPISODE_LENGTH_S = 4.0
PLAY_EPISODE_LENGTH_S = 6.0

NUM_ENVS = 1024
PLAY_NUM_ENVS = 1
ENV_SPACING = 0.4
SIM_NCONMAX = 256
SIM_NJMAX = 512

Q_MAX = 0.045
DQ_MAX = 0.003
V_MAX = 0.02
FTH = 0.05
OV_MAX = 0.0001
XI_MAX = 0.006
OBJECT_HALF_HEIGHT = 0.05
OBJECT_MASS = 0.1

WO_RANGE = (0.01, 0.035)
FGOAL_RANGE = (0.05, 1.0)
KAPPA_RANGE = (0.0, 1.0)
M_RANGE = (0.5, 5.0)
CURRICULUM_WO_RANGE_INITIAL = (0.020, 0.025)
CURRICULUM_WO_RANGE_FINAL = (0.015, 0.035)
CURRICULUM_OY_RANGE_INITIAL = (0.0, 0.0)
CURRICULUM_OY_RANGE_FINAL = (-0.040, 0.040)

NOISE_Q = 0.000027
NOISE_F = 0.013

SOLREF_HARD = (0.008, 0.9)
SOLREF_SOFT = (0.025, 1.1)
SOLIMP_HARD = (0.001, 0.99, 0.002, 0.5, 2.0)
SOLIMP_SOFT = (0.001, 0.99, 0.01, 0.5, 2.0)

ROBOT_JOINT_CFG = SceneEntityCfg(
    "robot", joint_names=("finger_joint_l", "finger_joint_r")
)
OBJECT_GEOM_CFG = SceneEntityCfg("object", geom_names=("object_geom",))
OBJECT_BODY_CFG = SceneEntityCfg("object", body_names=("object_body",))
ROBOT_PAD_GEOM_CFG = SceneEntityCfg(
    "robot",
    geom_names=(
        "pad_1_l",
        "pad_2_l",
        "pad_3_l",
        "pad_4_l",
        "pad_5_l",
        "pad_1_r",
        "pad_2_r",
        "pad_3_r",
        "pad_4_r",
        "pad_5_r",
    ),
)
ROBOT_ACTUATOR_CFG = SceneEntityCfg(
    "robot", actuator_names=ROBOT_ACTUATOR_NAMES
)

LEFT_PAD_GEOMS = ("pad_1_l", "pad_2_l", "pad_3_l", "pad_4_l", "pad_5_l")
RIGHT_PAD_GEOMS = ("pad_1_r", "pad_2_r", "pad_3_r", "pad_4_r", "pad_5_r")

FORCE_REWARD_WEIGHT = 4.0
CONTACT_REWARD_WEIGHT = 1.0
PROX_REWARD_WEIGHT = 1.0
FORCE_REWARD_WEIGHT_FINAL = 12.0
OBJ_PENALTY_WEIGHT = 0.0
OBJ_PENALTY_WEIGHT_FINAL = -10.0
ACTION_PENALTY_WEIGHT = 0.0
ACTION_PENALTY_WEIGHT_FINAL = -3.0

WANDB_PROJECT = "learning_fc_mjlab"
