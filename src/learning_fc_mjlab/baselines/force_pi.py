"""面向 mjlab 力控任务的经典 PI 力控制基线。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from mjlab.rl import RslRlVecEnvWrapper

import wandb

from .. import make_env
from ..tasks.gripper_tactile.constants import DQ_MAX
from ..tasks.gripper_tactile.mdp import observations as obs


class ForcePIController:
    """从参考项目迁移而来的最小 PI 力控制器。"""

    def __init__(
        self,
        env,
        *,
        kp: float = 0.18,
        ki: float = 1.13,
        stiffness: float = 160.0,
        closing_vel: float = 0.02,
        integral_limit: float | None = None,
        stiffness_alpha: float = 0.1,
        stiffness_min: float = 20.0,
        stiffness_max: float = 2_000.0,
        stiffness_dq_min: float = 5e-5,
        contact_stable_steps: int = 3,
    ) -> None:
        """初始化 PI 力控制器。

        Args:
            env: `ManagerBasedRlEnv` 环境实例。
            kp: PI 控制器的比例系数。
            ki: PI 控制器的积分系数。
            stiffness: 物体刚度，用于把力误差换算成位置增量。
            closing_vel: 位置控制阶段的闭合速度。
            integral_limit: 积分项绝对值上界；为 `None` 时按单步最大动作推导。
            stiffness_alpha: 在线刚度估计的指数滑动平均系数。
            stiffness_min: 在线刚度估计的下界。
            stiffness_max: 在线刚度估计的上界。
            stiffness_dq_min: 更新刚度估计所需的最小关节位移。
            contact_stable_steps: 连续接触若干步后才更新刚度估计。
        """
        self.env = env
        self.kp = kp
        self.ki = ki
        self.stiffness = stiffness
        self.closing_vel = closing_vel
        self.stiffness_alpha = stiffness_alpha
        self.stiffness_min = stiffness_min
        self.stiffness_max = stiffness_max
        self.stiffness_dq_min = stiffness_dq_min
        self.contact_stable_steps = contact_stable_steps
        if integral_limit is None:
            denom = max(abs(self.ki), 1e-6)
            integral_limit = DQ_MAX / denom
        self.integral_limit = integral_limit
        self.reset()

    def reset(self) -> None:
        """重置控制器状态，清除手指状态、积分误差和历史缓存。"""
        self.joint_transition = torch.zeros(
            (self.env.num_envs, 2), device=self.env.device, dtype=torch.bool
        )
        self.error_integral = torch.zeros(
            (self.env.num_envs, 2), device=self.env.device
        )
        self.stiffness_hat = torch.full(
            (self.env.num_envs, 2),
            self.stiffness,
            device=self.env.device,
        )
        self.contact_steps = torch.zeros(
            (self.env.num_envs, 2), device=self.env.device, dtype=torch.int64
        )
        self.prev_force = torch.zeros(
            (self.env.num_envs, 2), device=self.env.device
        )
        self.prev_joint_pos = torch.zeros(
            (self.env.num_envs, 2), device=self.env.device
        )
        self.prev_valid = torch.zeros(
            (self.env.num_envs, 2), device=self.env.device, dtype=torch.bool
        )

    def _update_stiffness_estimate(
        self,
        *,
        in_contact: torch.Tensor,
        force: torch.Tensor,
        joint_pos: torch.Tensor,
    ) -> None:
        """根据局部 `df/dq` 更新每根手指的有效刚度估计。"""
        self.contact_steps = torch.where(
            in_contact,
            self.contact_steps + 1,
            torch.zeros_like(self.contact_steps),
        )
        stable_contact = self.contact_steps >= self.contact_stable_steps
        valid = stable_contact & self.prev_valid

        compression_delta = self.prev_joint_pos - joint_pos
        force_delta = force - self.prev_force
        informative = (
            valid
            & (torch.abs(compression_delta) >= self.stiffness_dq_min)
            & (compression_delta * force_delta > 0.0)
        )
        if torch.any(informative):
            stiffness_inst = torch.clamp(
                force_delta[informative] / compression_delta[informative],
                min=self.stiffness_min,
                max=self.stiffness_max,
            )
            self.stiffness_hat[informative] = (
                (1.0 - self.stiffness_alpha) * self.stiffness_hat[informative]
                + self.stiffness_alpha * stiffness_inst
            )

        self.prev_force.copy_(force)
        self.prev_joint_pos.copy_(joint_pos)
        self.prev_valid |= in_contact

    def __call__(self, actor_obs: torch.Tensor) -> torch.Tensor:
        """计算力控制动作（三阶段：闭合 -> 等待真实接触 -> PI 力控）。

        Args:
            actor_obs: `actor` 观测张量；本控制器直接读取环境状态，因此不使用该参数。

        Returns:
            归一化到 `[-1, 1]` 的夹爪动作张量，形状为 `(num_envs, 2)`。
            `-1` 表示全速闭合，`+1` 表示全速张开。
        """
        del actor_obs
        state = obs.force_control_state(self.env)
        force = state["force"]       # x 分量取 abs 后恒为非负，无需再处理符号
        goal = state["goal"]
        in_contact = state["in_contact"]
        had_contact = state["had_contact"]
        joint_pos = state["joint_pos_raw"]
        goal_force = goal.unsqueeze(-1)
        action = torch.zeros((self.env.num_envs, 2), device=self.env.device)
        self._update_stiffness_estimate(
            in_contact=in_contact,
            force=force,
            joint_pos=joint_pos,
        )

        close_action = -1.0  # 对标参考项目，全速闭合

        for finger in range(2):
            need_close = (~self.joint_transition[:, finger]) & (
                force[:, finger] < 0.05
            )
            action[need_close, finger] = close_action
            transition = (~self.joint_transition[:, finger]) & (~need_close)
            self.joint_transition[transition, finger] = True

        ready = torch.all(self.joint_transition, dim=1)
        full_contact = torch.all(had_contact, dim=1)
        waiting_contact = ready & ~full_contact
        if torch.any(waiting_contact):
            waiting_action = torch.where(
                had_contact[waiting_contact],
                torch.zeros_like(force[waiting_contact]),
                torch.full_like(force[waiting_contact], close_action),
            )
            action[waiting_contact] = waiting_action

        active = ready & full_contact
        if torch.any(active):
            delta_f = goal_force[active] - force[active]  # (n, 2)
            delta_q = delta_f / self.stiffness_hat[active]
            candidate_integral = torch.clamp(
                self.error_integral[active]
                + delta_q * self.env.step_dt,
                -self.integral_limit,
                self.integral_limit,
            )
            correction = self.kp * delta_q + self.ki * candidate_integral
            unclamped_action = -correction / DQ_MAX
            saturated = torch.abs(unclamped_action) > 1.0
            reinforcing = unclamped_action * delta_q < 0.0
            integrate_mask = ~(saturated & reinforcing)
            self.error_integral[active] = torch.where(
                integrate_mask,
                candidate_integral,
                self.error_integral[active],
            )
            correction = (
                self.kp * delta_q
                + self.ki * self.error_integral[active]
            )
            # `correction > 0` 表示力不足，因此输出闭合方向的负动作。
            action[active] = -correction / DQ_MAX

        return torch.clamp(action, -1.0, 1.0)


class BaselinePolicy:
    """把 PI 控制器包装成与 RL policy 一致的可调用接口。"""

    def __init__(self, env: RslRlVecEnvWrapper) -> None:
        """包装 PI 控制器，使其输出形状与 RL 策略一致。

        Args:
            env: 已包装的 `RslRlVecEnvWrapper` 环境。
        """
        self.env = env
        self.controller = ForcePIController(env.unwrapped)
        self.action_shape = tuple(env.unwrapped.action_space.shape)

    def reset(self) -> None:
        """在一个 episode 开始时重置控制器状态。"""
        self.controller.reset()

    def __call__(self, actor_obs: torch.Tensor) -> torch.Tensor:
        """返回与 RL actor 输出形状一致的归一化动作。"""
        action = self.controller(actor_obs)
        return action.reshape(self.action_shape)


def _init_wandb_run(
    *,
    project: str,
    name: str,
    job_type: str,
    config: dict[str, Any],
):
    """初始化 wandb；若失败，则退化为仅本地运行。"""
    try:
        return wandb.init(
            project=project,
            name=name,
            job_type=job_type,
            config=config,
        )
    except Exception as exc:  # pragma: no cover - 容错降级
        print(
            f"[WARN] wandb init failed, continuing without remote logging: {exc}"
        )
        return None


def rollout_policy(env, policy, *, episodes: int = 8) -> dict[str, float]:
    """对策略执行固定数量的 episode，并返回标量指标。"""
    episode_returns: list[float] = []
    final_force_errors: list[float] = []
    closure_success: list[float] = []

    for _ in range(episodes):
        observations, _ = env.reset()
        if hasattr(policy, "reset"):
            policy.reset()
        actor_obs = observations["actor"]
        terminated = torch.zeros(
            env.num_envs, device=env.device, dtype=torch.bool
        )
        truncated = torch.zeros_like(terminated)
        cumulative_reward = torch.zeros(env.num_envs, device=env.device)
        while not bool(torch.all(terminated | truncated)):
            action = policy(actor_obs) if callable(policy) else policy
            observations, reward, terminated, truncated, info = env.step(action)
            del info
            actor_obs = observations["actor"]
            cumulative_reward += reward
        state = obs.force_control_state(env)
        episode_returns.append(float(cumulative_reward.mean().cpu().item()))
        final_force_errors.append(
            float(torch.abs(state["force_delta"]).mean().cpu().item())
        )
        closure_success.append(
            float(
                torch.all(state["had_contact"], dim=1)
                .float()
                .mean()
                .cpu()
                .item()
            )
        )

    return {
        "episode_return_mean": sum(episode_returns) / len(episode_returns),
        "force_error_mean": sum(final_force_errors) / len(final_force_errors),
        "closure_success_rate": sum(closure_success) / len(closure_success),
    }


def main() -> None:
    """CLI 入口：运行 ForcePI 基线评估并记录指标。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--wandb-project", default="learning_fc_mjlab")
    parser.add_argument("--wandb-name", default="force_pi_baseline")
    parser.add_argument("--output-dir", default="artifacts/baselines")
    args = parser.parse_args()

    run = _init_wandb_run(
        project=args.wandb_project,
        name=args.wandb_name,
        job_type="baseline",
        config={"episodes": args.episodes, "device": args.device},
    )

    env = make_env(
        play=True, device=args.device, render_mode=None, auto_reset=False
    )
    controller = ForcePIController(env)
    metrics = rollout_policy(env, controller, episodes=args.episodes)
    prefixed = {f"baseline/{k}": v for k, v in metrics.items()}

    if run is not None:
        run.log(prefixed)
        run.summary.update(prefixed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "force_pi_metrics.json"
    output_path.write_text(json.dumps(prefixed, indent=2))
    print(json.dumps(prefixed, indent=2))

    env.close()
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
