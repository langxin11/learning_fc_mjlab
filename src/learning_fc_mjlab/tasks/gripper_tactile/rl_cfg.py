"""PPO config for the gripper tactile task."""

from __future__ import annotations

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from .constants import WANDB_PROJECT


def gripper_tactile_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Default PPO runner config with wandb logging enabled."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(256, 256),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(256, 256),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.02,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=3.0e-4,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name="learning_fc_mjlab",
        logger="wandb",
        wandb_project=WANDB_PROJECT,
        wandb_tags=("force-control", "gripper", "mjlab"),
        upload_model=True,
        save_interval=50,
        num_steps_per_env=48,
        max_iterations=4000,
    )
