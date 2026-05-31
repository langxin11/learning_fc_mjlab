"""Environment config for the mjlab force-control task."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import time_out
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    MetricsTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from .constants import (
    ACTION_PENALTY_WEIGHT,
    ACTION_PENALTY_WEIGHT_FINAL,
    CONTACT_REWARD_WEIGHT,
    CURRICULUM_OY_RANGE_FINAL,
    CURRICULUM_OY_RANGE_INITIAL,
    CURRICULUM_WO_RANGE_FINAL,
    CURRICULUM_WO_RANGE_INITIAL,
    DECIMATION,
    ENV_SPACING,
    EPISODE_LENGTH_S,
    FORCE_REWARD_WEIGHT,
    FORCE_REWARD_WEIGHT_FINAL,
    FRAME_STACK,
    LEFT_PAD_GEOMS,
    NUM_ENVS,
    OBJ_PENALTY_WEIGHT,
    OBJ_PENALTY_WEIGHT_FINAL,
    PLAY_EPISODE_LENGTH_S,
    PLAY_NUM_ENVS,
    PROX_REWARD_WEIGHT,
    RIGHT_PAD_GEOMS,
    ROBOT_ACTUATOR_CFG,
    SIM_NCONMAX,
    SIM_NJMAX,
    TIMESTEP,
)
from .mdp import curriculums, events, metrics, observations as obs, rewards
from .object_cfg import build_object_cfg
from .robot_cfg import build_action_cfg, build_robot_cfg


def _pad_sensor(name: str, primary_geoms: tuple[str, ...]) -> ContactSensorCfg:
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(
            mode="geom", pattern=primary_geoms, entity="robot"
        ),
        secondary=ContactMatch(
            mode="geom", pattern="object_geom", entity="object"
        ),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )


def make_gripper_tactile_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the tactile force-control environment config."""
    observations = {
        "actor": ObservationGroupCfg(
            {
                "state": ObservationTermCfg(
                    func=obs.actor_state, history_length=FRAME_STACK
                ),
            },
            enable_corruption=False,
        ),
        "critic": ObservationGroupCfg(
            {
                "state": ObservationTermCfg(
                    func=obs.critic_state, history_length=FRAME_STACK
                ),
            },
            enable_corruption=False,
        ),
    }

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            entities={"robot": build_robot_cfg(), "object": build_object_cfg()},
            num_envs=NUM_ENVS,
            env_spacing=ENV_SPACING,
            terrain=TerrainEntityCfg(terrain_type="plane"),
            sensors=(
                _pad_sensor("left_pad_contacts", LEFT_PAD_GEOMS),
                _pad_sensor("right_pad_contacts", RIGHT_PAD_GEOMS),
            ),
        ),
        observations=observations,
        actions={"gripper_delta": build_action_cfg()},
        events={
            "reset_scene": EventTermCfg(
                func=events.reset_gripper_tactile_scene,
                mode="reset",
                params={
                    "wo_range": CURRICULUM_WO_RANGE_INITIAL,
                    "oy_range": CURRICULUM_OY_RANGE_INITIAL,
                },
            ),
            "robot_pd_gains": EventTermCfg(
                func=events.randomize_robot_pd_gains,
                mode="reset",
                params={"asset_cfg": ROBOT_ACTUATOR_CFG},
            ),
            "robot_effort_limits": EventTermCfg(
                func=events.randomize_robot_effort_limits,
                mode="startup",
                params={"asset_cfg": ROBOT_ACTUATOR_CFG},
            ),
        },
        rewards={
            "force_tracking": RewardTermCfg(
                func=rewards.force_tracking_reward, weight=FORCE_REWARD_WEIGHT
            ),
            "contact": RewardTermCfg(
                func=rewards.contact_reward, weight=CONTACT_REWARD_WEIGHT
            ),
            "object_proximity": RewardTermCfg(
                func=rewards.object_proximity_reward, weight=PROX_REWARD_WEIGHT
            ),
            "object_motion": RewardTermCfg(
                func=rewards.object_motion_penalty, weight=OBJ_PENALTY_WEIGHT
            ),
            "action_change": RewardTermCfg(
                func=rewards.action_change_penalty, weight=ACTION_PENALTY_WEIGHT
            ),
        },
        terminations={
            "time_out": TerminationTermCfg(func=time_out, time_out=True),
        },
        metrics={
            "force_tracking_error": MetricsTermCfg(
                func=metrics.force_tracking_error
            ),
            "closure_success": MetricsTermCfg(
                func=metrics.closure_success, reduce="last"
            ),
            "object_displacement": MetricsTermCfg(
                func=metrics.object_displacement
            ),
        },
        sim=SimulationCfg(
            nconmax=SIM_NCONMAX,
            njmax=SIM_NJMAX,
            mujoco=MujocoCfg(
                timestep=TIMESTEP,
                integrator="implicitfast",
                cone="elliptic",
                impratio=10.0,
            ),
        ),
        viewer=ViewerConfig(
            azimuth=153.0,
            distance=0.33,
            elevation=-49.0,
            lookat=(-0.001, -0.001, 0.045),
        ),
        curriculum={
            "force_control": CurriculumTermCfg(
                func=curriculums.force_control_curriculum
            )
        },
        decimation=DECIMATION,
        episode_length_s=EPISODE_LENGTH_S,
        auto_reset=True,
    )

    if play:
        cfg.scene.num_envs = PLAY_NUM_ENVS
        cfg.episode_length_s = PLAY_EPISODE_LENGTH_S
        cfg.curriculum = {}
        cfg.events["reset_scene"].params["wo_range"] = CURRICULUM_WO_RANGE_FINAL
        cfg.events["reset_scene"].params["oy_range"] = CURRICULUM_OY_RANGE_FINAL
        cfg.rewards["force_tracking"].weight = FORCE_REWARD_WEIGHT_FINAL
        cfg.rewards["object_motion"].weight = OBJ_PENALTY_WEIGHT_FINAL
        cfg.rewards["action_change"].weight = ACTION_PENALTY_WEIGHT_FINAL

    return cfg
