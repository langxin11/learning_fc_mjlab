"""Robot entity and action configuration."""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.actuator.xml_actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs.mdp.actions import RelativeJointPositionActionCfg

from .constants import DQ_MAX, Q_MAX

ASSET_DIR = Path(__file__).resolve().parents[2] / "assets"
ROBOT_XML = ASSET_DIR / "franka_force.xml"


def robot_spec() -> mujoco.MjSpec:
    """Load the copied gripper XML."""
    return mujoco.MjSpec.from_file(str(ROBOT_XML))


def build_robot_cfg() -> EntityCfg:
    """Build the robot entity from XML-defined actuators."""
    return EntityCfg(
        spec_fn=robot_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=(
                XmlActuatorCfg(
                    target_names_expr=("finger_joint_l", "finger_joint_r"),
                    command_field="position",
                ),
            ),
        ),
        init_state=EntityCfg.InitialStateCfg(
            joint_pos={"finger_joint_l": Q_MAX, "finger_joint_r": Q_MAX},
            joint_vel={".*": 0.0},
        ),
    )


def build_action_cfg() -> RelativeJointPositionActionCfg:
    """Build relative position delta control."""
    return RelativeJointPositionActionCfg(
        entity_name="robot",
        actuator_names=("finger_joint_l", "finger_joint_r"),
        scale=DQ_MAX,
        clip={
            "finger_joint_l": (-DQ_MAX, DQ_MAX),
            "finger_joint_r": (-DQ_MAX, DQ_MAX),
        },
    )
