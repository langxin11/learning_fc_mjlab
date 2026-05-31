"""多目标力点系统评估与图表生成。

对标参考项目的 ``tactile_eval()`` 流水线，产出三类图表：
  - baseline 对比散点图（RL 策略 vs ForcePI 基线，多目标力点）
  - 6 面板详细 rollout 时序图（策略和基线各一张）
  - 刚度鲁棒性变化图（多个 kappa 水平下的力/动作轨迹）
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Any

import matplotlib
import matplotlib.pyplot as plt
import mediapy as media
import numpy as np
import scienceplots  # noqa: F401
import torch
import typer
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab.utils.os import get_wandb_checkpoint_path

from . import TASK_ID, load_env_cfg
from .baselines.force_pi import ForcePIController
from .tasks.gripper_tactile.constants import (
    FGOAL_RANGE,
    KAPPA_RANGE,
    M_RANGE,
    SOLIMP_HARD,
    SOLIMP_SOFT,
    SOLREF_HARD,
    SOLREF_SOFT,
    V_MAX,
)
from .tasks.gripper_tactile.mdp.observations import force_control_state
from .tasks.gripper_tactile.mdp.rewards import all_sub_rewards

# 注册 `science` / `no-latex` 绘图样式。

matplotlib.use("Agg")
plt.style.use(["science", "no-latex"])

app = typer.Typer(help=__doc__, add_completion=False)

# ---- data structures -------------------------------------------

type Policy = Callable[[torch.Tensor], torch.Tensor]
REFERENCE_FMAX = 0.315


@dataclass
class EpisodeData:
    """单个 episode 的逐步轨迹数据."""

    goal: float
    q: list[np.ndarray] = field(default_factory=list)
    force: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    sub_rewards: dict[str, list[float]] = field(default_factory=dict)
    in_contact: list[np.ndarray] = field(default_factory=list)
    had_contact: list[np.ndarray] = field(default_factory=list)
    obj_vy: list[float] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)

    @property
    def cumr(self) -> float:
        """返回整个 episode 的累计奖励。"""
        return float(np.sum(self.rewards))

    @property
    def force_error(self) -> float:
        """返回最后一步的平均绝对力跟踪误差。"""
        if not self.force:
            return 0.0
        return float(np.mean(np.abs(self.goal - np.array(self.force)[-1])))


@dataclass
class SweepResult:
    """多目标力点 sweep 聚合结果."""

    goals: np.ndarray
    episodes: dict[float, EpisodeData] = field(default_factory=dict)

    @property
    def cumr_array(self) -> np.ndarray:
        """按 sweep 顺序返回每个目标力点的累计奖励。"""
        return np.array([self.episodes[g].cumr for g in self.goals])

    @property
    def force_error_array(self) -> np.ndarray:
        """按 sweep 顺序返回每个目标力点的最终力误差。"""
        return np.array([self.episodes[g].force_error for g in self.goals])

    @property
    def summary(self) -> dict[str, float]:
        """返回本次 sweep 的标量汇总统计。"""
        return {
            "mean_cumr": float(np.mean(self.cumr_array)),
            "std_cumr": float(np.std(self.cumr_array)),
            "mean_force_err": float(np.mean(self.force_error_array)),
        }


# ---- data collection -------------------------------------------


def _apply_stiffness(env: ManagerBasedRlEnv, kappa: float) -> None:
    """在 HARD/SOFT 之间线性插值 solref/solimp/force_scale."""
    s, h = kappa, 1.0 - kappa
    dev = env.device
    sr = h * torch.tensor(SOLREF_HARD, device=dev) + s * torch.tensor(SOLREF_SOFT, device=dev)
    si = h * torch.tensor(SOLIMP_HARD, device=dev) + s * torch.tensor(SOLIMP_SOFT, device=dev)

    gids = torch.as_tensor(env.scene["object"].indexing.geom_ids, device=dev, dtype=torch.int)
    eids = torch.arange(env.num_envs, device=dev, dtype=torch.int)
    eg, gg = torch.meshgrid(eids, gids, indexing="ij")
    env.sim.model.geom_solref[eg, gg, :] = sr[None, None, :]
    env.sim.model.geom_solimp[eg, gg, :] = si[None, None, :]
    env._lfc_force_scale[:] = M_RANGE[0] + h * (M_RANGE[1] - M_RANGE[0])


def _force_scale_from_kappa(kappa: float) -> float:
    """返回参考项目在给定 kappa 下使用的 force scale。"""
    return float(M_RANGE[0] + (1.0 - kappa) * (M_RANGE[1] - M_RANGE[0]))


def _goal_upper_from_kappa(kappa: float) -> float:
    """返回固定 kappa 下、贴近参考项目的目标力上界。"""
    return 0.97 * REFERENCE_FMAX * _force_scale_from_kappa(kappa)


def collect_episode(
    env: ManagerBasedRlEnv,
    policy: Policy,
    goal: float,
    *,
    stiffness_override: float | None = None,
    capture_frames: bool = False,
) -> EpisodeData:
    """在固定目标力下运行一个 episode，逐帧收集诊断数据.

    Args:
        env: 需设为 num_envs=1，且 `auto_reset=False`。
        policy: `(actor_obs) -> action_tensor`。
        goal: 在 reset 后写入 `env._lfc_goal`，覆盖随机目标值。
        stiffness_override: 若非 `None`，则在 reset 后覆盖刚度。
        capture_frames: 是否同时抓取离屏渲染帧用于生成诊断视频。

    Returns:
        包含全部逐步数据的 `EpisodeData`。
    """
    obs, _ = env.reset()
    env._lfc_goal[:] = goal
    if stiffness_override is not None:
        _apply_stiffness(env, stiffness_override)
    if hasattr(policy, "reset"):
        policy.reset()

    data = EpisodeData(goal=goal)
    done = torch.zeros(1, device=env.device, dtype=torch.bool)
    trunc = torch.zeros_like(done)

    while not bool(torch.all(done | trunc)):
        state = force_control_state(env)
        data.q.append(state["joint_pos_raw"][0].cpu().numpy().copy())
        data.force.append(state["force"][0].cpu().numpy().copy())
        data.in_contact.append(state["in_contact"][0].cpu().numpy().copy())
        data.had_contact.append(state["had_contact"][0].cpu().numpy().copy())
        data.obj_vy.append(float(state["object_vy"][0].cpu()))
        if capture_frames:
            frame = env.render()
            if frame is None:
                raise RuntimeError(
                    "capture_frames=True requires env.render_mode='rgb_array'"
                )
            data.frames.append(_extract_rgb_frame(frame))

        action = policy(obs["actor"])
        obs, reward, done, trunc, _ = env.step(action)

        data.actions.append(action[0].cpu().numpy().copy())
        data.rewards.append(float(reward[0].cpu()))
        for k, v in all_sub_rewards(env).items():
            data.sub_rewards.setdefault(k, []).append(float(v[0].cpu()))
    return data


def sweep_goals(
    env: ManagerBasedRlEnv,
    policy: Policy,
    goals: np.ndarray,
    **kwargs: Any,
) -> SweepResult:
    """对每个目标力点运行一个 episode."""
    result = SweepResult(goals=goals)
    for g in goals:
        result.episodes[g] = collect_episode(env, policy, g, **kwargs)
    return result


# ---- plotting --------------------------------------------------


def _extract_rgb_frame(frame: np.ndarray) -> np.ndarray:
    """在渲染器返回批量帧时，取出第一帧 RGB 图像。"""
    return frame[0] if frame.ndim == 4 else frame


def _trace_dict(ep: EpisodeData) -> dict[str, Any]:
    """序列化单个 episode 的轨迹，便于后续检查。"""
    return {
        "goal": ep.goal,
        "force_error": ep.force_error,
        "cumr": ep.cumr,
        "n_steps": len(ep.rewards),
        "force": np.asarray(ep.force).tolist(),
        "actions": np.asarray(ep.actions).tolist(),
        "rewards": list(ep.rewards),
        "in_contact": np.asarray(ep.in_contact).astype(int).tolist(),
        "had_contact": np.asarray(ep.had_contact).astype(int).tolist(),
        "object_vy": list(ep.obj_vy),
        "sub_rewards": ep.sub_rewards,
    }


def _flatten(episodes: dict[float, EpisodeData]) -> dict[str, np.ndarray]:
    """将多 episode 数据拼接为连续数组，返回 {key: arr}."""
    lengths, qs, fs, acts, goals_l, cumrs = [], [], [], [], [], []
    sr_keys = list(next(iter(episodes.values())).sub_rewards.keys())
    sr_vals: dict[str, list[float]] = {k: [] for k in sr_keys}

    for goal, ep in episodes.items():
        n = len(ep.rewards)
        lengths.append(n)
        qs.extend(ep.q)
        fs.extend(ep.force)
        acts.extend(ep.actions)
        goals_l.extend([goal] * n)
        cumrs.extend(np.cumsum(ep.rewards).tolist())
        for k in sr_keys:
            sr_vals[k].extend(ep.sub_rewards.get(k, [0.0] * n))

    return {
        "q": np.array(qs), "force": np.array(fs), "actions": np.array(acts),
        "goals": np.array(goals_l), "cumr": np.array(cumrs),
        "lengths": np.array(lengths),
        **{k: np.array(v) for k, v in sr_vals.items()},
    }


def _episode_vlines(ax, lengths: np.ndarray, *, total: int) -> None:
    for rl in np.cumsum(lengths)[:-1]:
        ax.axvline(rl, lw=0.7, ls="dashed", c="grey")
    ax.set_xlim(0, int(total * 1.03))


def plot_baseline_comparison(
    goals: np.ndarray,
    rl: SweepResult,
    baseline: SweepResult,
    *,
    title: str = "Force Control - Baseline Comparison",
    save: str | Path | None = None,
) -> plt.Figure:
    """Baseline 对比散点图."""
    fig, ax = plt.subplots(figsize=(6, 5.5), layout="constrained")
    rl_c, ba_c = rl.cumr_array, baseline.cumr_array

    for arr, label, color in [(rl_c, "RL", "C0"), (ba_c, "Base", "C1")]:
        m, s = np.mean(arr), np.std(arr)
        ax.scatter(goals, arr, c=color, alpha=0.8, label=f"{label} {m:.0f}±{s:.0f}")
        ax.axhline(m, c=color, lw=0.8, ls="--")
        ax.fill_between(goals, m - s, m + s, color=color, alpha=0.12)

    ax.set(xlabel="$f_{\\mathrm{goal}}$", ylabel="Cumulative Reward", title=title)
    ax.legend()
    if save:
        fig.savefig(save, dpi=200, bbox_inches="tight")
    return fig


def plot_rollout_6panel(
    env: ManagerBasedRlEnv,
    episodes: dict[float, EpisodeData],
    *,
    title: str = "",
    save: str | Path | None = None,
) -> plt.Figure:
    """6 面板 rollout 时序图。"""
    d = _flatten(episodes)
    x = np.arange(len(d["q"]))
    lens = d["lengths"]
    total = len(d["q"])
    reward_styles = {
        "force_tracking": ("Force Tracking", "#0f766e", "-"),
        "contact": ("Contact", "#1d4ed8", "--"),
        "object_proximity": ("Object Proximity", "#b45309", "-."),
        "object_motion": ("Object Motion Penalty", "#7c3aed", ":"),
        "action_change": ("Action Change Penalty", "#374151", (0, (5, 1))),
    }
    title_fs = 13
    legend_fs = 10
    tick_fs = 10
    text_fs = 9

    # 关节速度通过位置差分计算。
    qdot = np.zeros_like(d["q"])
    qdot[1:] = (d["q"][1:] - d["q"][:-1]) / env.step_dt
    for off in np.cumsum(lens)[:-1]:
        qdot[int(off)] = 0.0

    fig, axes = plt.subplots(3, 2, figsize=(13, 8), layout="constrained")
    (ax_q, ax_f), (ax_v, ax_a), (ax_r, ax_c) = axes  # type: ignore[misc]
    for ax in axes.flat:
        ax.tick_params(labelsize=tick_fs)

    # [0,0] 关节位置
    ax_q.set_title("Joint Position", fontsize=title_fs)
    ax_q.plot(x, d["q"][:, 0], lw=0.9, label="Left")
    ax_q.plot(x, d["q"][:, 1], lw=0.9, label="Right")
    ax_q.legend(fontsize=legend_fs, loc="upper right")
    _episode_vlines(ax_q, lens, total=total)

    # [0,1] 接触力
    ax_f.set_title("Contact Forces", fontsize=title_fs)
    ax_f.plot(x, d["force"][:, 0], lw=0.9, label="Left")
    ax_f.plot(x, d["force"][:, 1], lw=0.9, label="Right")
    ax_f.plot(
        d["goals"],
        c="grey",
        lw=0.8,
        ls="--",
        label="Goal",
    )
    ax_f.legend(fontsize=legend_fs)
    _episode_vlines(ax_f, lens, total=total)

    # [1,0] 关节速度
    ax_v.set_title("Joint Velocity", fontsize=title_fs)
    ax_v.plot(x, qdot[:, 0], lw=0.9, label="Left")
    ax_v.plot(x, qdot[:, 1], lw=0.9, label="Right")
    for v in (-V_MAX, V_MAX):
        ax_v.axhline(v, lw=0.5, ls="dashed", c="grey")
    ax_v.set_ylim(-1.25 * V_MAX, 1.25 * V_MAX)
    ax_v.legend(fontsize=legend_fs, loc="upper right")
    _episode_vlines(ax_v, lens, total=total)

    # [1,1] 动作
    ax_a.set_title("Actions", fontsize=title_fs)
    ax_a.plot(x, d["actions"][:, 0], lw=0.9, label="Left")
    ax_a.plot(x, d["actions"][:, 1], lw=0.9, label="Right")
    for v in (-1, 0, 1):
        ax_a.axhline(v, lw=0.5, ls="dashed", c="grey")
    ax_a.set_ylim(-1.5, 1.05)
    ax_a.legend(fontsize=legend_fs, loc="upper right")
    _episode_vlines(ax_a, lens, total=total)

    # [2,0] 子奖励
    ax_r.set_title("Partial Rewards", fontsize=title_fs)
    reward_keys = [
        key
        for key in d
        if key not in ("q", "force", "actions", "goals", "cumr", "lengths")
    ]
    for key in reward_keys:
        vals = d[key]
        if len(vals) == total:
            label, color, linestyle = reward_styles.get(
                key,
                (key.replace("_", " ").title(), "#374151", "-"),
            )
            ax_r.plot(
                x,
                vals,
                lw=1.0,
                label=label,
                c=color,
                ls=linestyle,
                alpha=0.95,
            )
    _, labels = ax_r.get_legend_handles_labels()
    if labels:
        ax_r.legend(fontsize=legend_fs, ncol=2)
    _episode_vlines(ax_r, lens, total=total)

    # [2,1] 累计奖励
    ax_c.set_title("Cumulative Reward", fontsize=title_fs)
    ax_c.plot(x, d["cumr"], c="C3", lw=1.1, label="Cumulative Reward")
    top = np.max(d["cumr"]) * 0.9 if np.max(d["cumr"]) > 0 else 0.0
    off = 0
    for L, cum in zip(lens, np.split(d["cumr"], np.cumsum(lens)[:-1]), strict=False):
        ax_c.text(
            off + int(0.29 * L),
            top,
            str(int(cum[-1])),
            fontsize=text_fs,
        )
        off += L
    ax_c.legend(fontsize=legend_fs, loc="upper left")
    _episode_vlines(ax_c, lens, total=total)

    fig.suptitle(title, fontsize=14)  # type: ignore[arg-type]
    if save:
        fig.savefig(save, dpi=200, bbox_inches="tight")
    return fig


def plot_stiffness_variation(
    kappas: list[float],
    results: list[SweepResult],
    *,
    title: str = "Stiffness Variation",
    save: str | Path | None = None,
) -> plt.Figure:
    """刚度鲁棒性变化图。"""
    n = len(kappas)
    fig, axes = plt.subplots(n, 2, figsize=(10, 0.5 + n * 2.5), layout="constrained")
    if n == 1:
        axes = axes.reshape(1, -1)  # type: ignore[unreachable]
    axes[0, 0].set_title("Forces")
    axes[0, 1].set_title("Actions")

    for i, (kappa, res) in enumerate(zip(kappas, results, strict=False)):
        d = _flatten(res.episodes)
        x = np.arange(len(d["force"]))
        fmax = (M_RANGE[0] + (1 - kappa) * (M_RANGE[1] - M_RANGE[0])) * 0.315

        axes[i, 0].plot(x, d["force"], lw=0.7)
        axes[i, 0].plot(d["goals"], c="grey", lw=0.6)
        axes[i, 0].axhline(fmax, lw=0.5, ls="dashed", c="C3")
        axes[i, 0].set_ylabel(rf"$\kappa={kappa:.2f}$" "\n" rf"$f_{{\mathrm{{max}}}}={fmax:.2f}$")
        axes[i, 0].set_ylim(-0.05, max(fmax * 1.15, 0.3))

        axes[i, 1].plot(x, d["actions"], lw=0.7)
        axes[i, 1].set_ylim(-1.05, 0.3)

        for ax in (axes[i, 0], axes[i, 1]):
            _episode_vlines(ax, d["lengths"], total=len(x))

    fig.suptitle(title, fontsize=11)  # type: ignore[arg-type]
    if save:
        fig.savefig(save, dpi=200, bbox_inches="tight")
    return fig


def write_diagnostic_video(
    ep: EpisodeData,
    *,
    label: str,
    save: Path,
    fps: int,
) -> None:
    """导出左右并排的诊断视频，包含仿真画面和时序曲线。"""
    if not ep.frames:
        raise ValueError("EpisodeData.frames is empty")

    force = np.asarray(ep.force)
    actions = np.asarray(ep.actions)
    rewards = np.asarray(ep.rewards)
    cumr = np.cumsum(rewards)
    contacts = np.asarray(ep.in_contact).astype(float)
    steps = np.arange(len(ep.frames))
    max_force = max(float(np.max(force)), float(ep.goal), 0.1)

    fig = plt.figure(figsize=(12, 7), layout="constrained")
    gs = fig.add_gridspec(3, 2, width_ratios=(1.55, 1.0))
    ax_img = fig.add_subplot(gs[:, 0])
    ax_force = fig.add_subplot(gs[0, 1])
    ax_action = fig.add_subplot(gs[1, 1], sharex=ax_force)
    ax_cumr = fig.add_subplot(gs[2, 1], sharex=ax_force)

    ax_img.set_axis_off()
    image_artist = ax_img.imshow(ep.frames[0])

    ax_force.set_title("Contact Force")
    ax_force.plot(steps, force[:, 0], lw=1.1, label="left")
    ax_force.plot(steps, force[:, 1], lw=1.1, label="right")
    ax_force.axhline(ep.goal, lw=1.0, ls="--", c="grey", label="goal")
    force_cursor = ax_force.axvline(0, lw=1.0, c="black", alpha=0.45)
    ax_force.set_ylim(-0.05, max_force * 1.2)
    ax_force.legend(fontsize="small", loc="upper right")

    ax_action.set_title("Action")
    ax_action.plot(steps, actions[:, 0], lw=1.0, label="left")
    ax_action.plot(steps, actions[:, 1], lw=1.0, label="right")
    for v in (-1.0, 0.0, 1.0):
        ax_action.axhline(v, lw=0.6, ls="dashed", c="grey", alpha=0.6)
    action_cursor = ax_action.axvline(0, lw=1.0, c="black", alpha=0.45)
    ax_action.set_ylim(-1.1, 1.1)
    ax_action.legend(fontsize="small", loc="upper right")

    ax_cumr.set_title("Contact / Cumulative Reward")
    ax_cumr.plot(steps, contacts[:, 0], lw=1.0, label="contact_l")
    ax_cumr.plot(steps, contacts[:, 1], lw=1.0, label="contact_r")
    ax_cumr.plot(steps, cumr, lw=1.1, c="C3", label="cum_reward")
    cumr_cursor = ax_cumr.axvline(0, lw=1.0, c="black", alpha=0.45)
    ax_cumr.set_xlabel("step")
    ax_cumr.legend(fontsize="small", loc="upper left")

    overlay = fig.text(
        0.70,
        0.975,
        "",
        ha="left",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )
    fig.suptitle(
        f"{label.upper()} Diagnostic Video  goal={ep.goal:.3f}",
        fontsize=12,
    )

    frames: list[np.ndarray] = []
    for idx, frame in enumerate(ep.frames):
        image_artist.set_data(frame)
        force_cursor.set_xdata([idx, idx])
        action_cursor.set_xdata([idx, idx])
        cumr_cursor.set_xdata([idx, idx])
        overlay.set_text(
            "\n".join(
                [
                    f"step={idx + 1}/{len(ep.frames)}",
                    f"force=({force[idx, 0]:.3f}, {force[idx, 1]:.3f})",
                    f"action=({actions[idx, 0]:.3f}, {actions[idx, 1]:.3f})",
                    f"contact={contacts[idx].astype(int).tolist()}",
                    f"reward={rewards[idx]:.3f}",
                    f"cumr={cumr[idx]:.3f}",
                    f"err={np.mean(np.abs(ep.goal - force[idx])):.3f}",
                ]
            )
        )
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(rgba[..., :3].copy())

    media.write_video(str(save), frames, fps=fps)
    plt.close(fig)


# ---- orchestration ---------------------------------------------


def run_evaluation(
    env: ManagerBasedRlEnv,
    rl_policy: Policy | None,
    baseline_policy: Policy | None,
    output_dir: Path,
    goals: np.ndarray,
    rollout_goals: np.ndarray,
    *,
    stiffness_sweep: bool = False,
    n_kappas: int = 5,
    tag: str = "default",
    record_video: bool = False,
    video_goal: float | None = None,
    video_fps: int = 25,
    fixed_kappa: float | None = None,
) -> dict[str, Any]:
    """运行完整评估流水线，生成全部图表.

    若 rl_policy/baseline_policy 之一为 None，仅评估非 None 的一方（对标 baseline_eval.py）。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    sweep_results: dict[str, SweepResult] = {}

    def _run(policy: Policy, label: str) -> dict[str, Any]:
        print(f"  [{label}] sweep ({len(goals)} goals) ...")
        r = sweep_goals(
            env,
            policy,
            goals,
            stiffness_override=fixed_kappa,
        )
        sweep_results[label] = r
        s = r.summary
        s = {f"{label}_{k}": v for k, v in s.items()}
        print(f"    cumr={s[f'{label}_mean_cumr']:.1f} ± {s[f'{label}_std_cumr']:.1f}  "
              f"ferr={s[f'{label}_mean_force_err']:.3f}")

        print(f"  [{label}] rollout plot ({len(rollout_goals)} goals) ...")
        rr = sweep_goals(
            env,
            policy,
            rollout_goals,
            stiffness_override=fixed_kappa,
        )
        plot_rollout_6panel(
            env, rr.episodes,
            title=f"{label.upper()} Rollouts [{tag}]",
            save=output_dir / f"{tag}_rollouts_{label}.png",
        )

        if stiffness_sweep:
            print(f"  [{label}] stiffness sweep ({n_kappas} kappas) ...")
            kappas = np.linspace(*KAPPA_RANGE, n_kappas)
            srs = [sweep_goals(env, policy, rollout_goals, stiffness_override=float(k)) for k in kappas]
            plot_stiffness_variation(
                [float(k) for k in kappas], srs,
                title=f"Stiffness - {label.upper()} [{tag}]",
                save=output_dir / f"{tag}_stiff_var_{label}.png",
            )

        if record_video:
            goal = (
                float(video_goal)
                if video_goal is not None
                else float(rollout_goals[len(rollout_goals) // 2])
            )
            print(f"  [{label}] diagnostic video (goal={goal:.4f}) ...")
            video_episode = collect_episode(
                env,
                policy,
                goal,
                stiffness_override=fixed_kappa,
                capture_frames=True,
            )
            video_path = output_dir / f"{tag}_diagnostic_{label}.mp4"
            write_diagnostic_video(
                video_episode,
                label=label,
                save=video_path,
                fps=video_fps,
            )
            trace_path = output_dir / f"{tag}_diagnostic_{label}.json"
            trace_path.write_text(
                json.dumps(_trace_dict(video_episode), indent=2)
            )
            s[f"{label}_video_path"] = str(video_path)
            s[f"{label}_video_trace_path"] = str(trace_path)

        raw = {"goals": goals.tolist(), label: {str(g): {"cumr": float(ep.cumr), "force_error": float(ep.force_error), "n_steps": len(ep.rewards)} for g, ep in r.episodes.items()}}  # noqa: E501
        p = output_dir / f"{tag}_sweep_{label}.json"
        p.write_text(json.dumps(raw, indent=2))
        s[f"{label}_raw_path"] = str(p)
        return s

    summary: dict[str, Any] = {}
    if baseline_policy is not None:
        summary |= _run(baseline_policy, "baseline")
    if rl_policy is not None:
        summary |= _run(rl_policy, "rl")

    # 仅在 RL 和 baseline 都存在时，才绘制对比图。
    if rl_policy is not None and baseline_policy is not None:
        print("  [comparison] 生成 baseline 对比图 ...")
        plot_baseline_comparison(
            goals,
            sweep_results["rl"],
            sweep_results["baseline"],
            title=f"Baseline Comparison [{tag}]",
            save=output_dir / f"{tag}_baseline_comparison.png",
        )

    plt.close("all")
    return summary


# ---- helpers ---------------------------------------------------


def _make_env(
    device: str,
    *,
    render_mode: str | None = None,
    video_width: int | None = None,
    video_height: int | None = None,
    seed: int | None = None,
) -> ManagerBasedRlEnv:
    cfg = load_env_cfg(TASK_ID, play=True)
    cfg.scene.num_envs = 1
    cfg.auto_reset = False
    if video_width is not None:
        cfg.viewer.width = video_width
    if video_height is not None:
        cfg.viewer.height = video_height
    env = ManagerBasedRlEnv(cfg, device=device, render_mode=render_mode)
    if seed is not None:
        env.seed(seed)
    return env


def _load_policy(env: ManagerBasedRlEnv, checkpoint: str | None, wandb_path: str | None, wandb_name: str | None) -> Policy:  # noqa: E501
    """加载 RL checkpoint，返回推理策略。"""
    agent_cfg = load_rl_cfg(TASK_ID)
    log_root = Path("logs/rsl_rl") / agent_cfg.experiment_name
    if checkpoint is None:
        if wandb_path is None:
            raise typer.BadParameter("trained 评估需要 --checkpoint 或 --wandb-run-path")
        checkpoint = str(get_wandb_checkpoint_path(log_root.resolve(), Path(wandb_path), wandb_name)[0])
    runner_cls = load_runner_cls(TASK_ID) or MjlabOnPolicyRunner
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = runner_cls(wrapped, asdict(agent_cfg), device=env.device)
    runner.load(checkpoint, load_cfg={"actor": True}, strict=True, map_location=env.device)
    return runner.get_inference_policy(device=env.device)  # type: ignore[return-value]


# ---- CLI -------------------------------------------------------


@app.command()
def main(
    agent: Annotated[str, typer.Option("--agent", "-a", help="评估目标：trained, baseline, both")] = "both",  # noqa: E501
    goals: Annotated[int, typer.Option("--goals", "-g", help="对比 sweep 的目标力点数量")] = 20,
    rollout_goals: Annotated[int, typer.Option("--rollout-goals", "-r", help="rollout 图的目标力点数量")] = 5,
    device: Annotated[str, typer.Option("--device", "-d", help="计算设备")] = "cuda:0" if torch.cuda.is_available() else "cpu",  # noqa: E501
    checkpoint: Annotated[str | None, typer.Option("--checkpoint", "-c", help="本地 checkpoint .pt 路径")] = None,  # noqa: E501
    wandb_run_path: Annotated[str | None, typer.Option("--wandb-run-path", help="wandb run 路径，自动定位 checkpoint")] = None,  # noqa: E501
    wandb_checkpoint_name: Annotated[str | None, typer.Option("--wandb-checkpoint-name", help="wandb checkpoint 名称")] = None,  # noqa: E501
    output_dir: Annotated[str, typer.Option("--output-dir", "-o", help="图表/JSON 输出目录")] = "artifacts/eval_sweep",
    tag: Annotated[str, typer.Option("--tag", "-t", help="输出文件名前缀")] = "default",
    stiffness: Annotated[bool, typer.Option("--stiffness/--no-stiffness", help="是否运行刚度 sweep")] = False,
    kappas: Annotated[int, typer.Option("--kappas", help="刚度 sweep 的 kappa 数量")] = 5,
    video: Annotated[bool, typer.Option("--video/--no-video", help="是否额外导出同屏诊断视频")] = False,
    video_goal: Annotated[float | None, typer.Option("--video-goal", help="诊断视频使用的目标力；默认取 rollout 目标力中点")] = None,
    video_fps: Annotated[int, typer.Option("--video-fps", help="诊断视频帧率")] = 25,
    video_width: Annotated[int | None, typer.Option("--video-width", help="离屏渲染宽度")] = None,
    video_height: Annotated[int | None, typer.Option("--video-height", help="离屏渲染高度")] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="评估随机种子，便于复现实验")] = None,
    fixed_kappa: Annotated[float | None, typer.Option("--fixed-kappa", help="固定接触刚度参数 kappa，便于贴近参考项目的确定性评估")] = None,
    goal_max_by_fmax: Annotated[bool, typer.Option("--goal-max-by-fmax/--no-goal-max-by-fmax", help="按参考项目协议，用固定 kappa 下的可达最大力裁剪目标力上界")] = False,
) -> None:
    """多目标力点系统评估 + 图表生成.

    示例:
        uv run python -m learning_fc_mjlab.evaluate_sweep -a baseline -g 5
        uv run python -m learning_fc_mjlab.evaluate_sweep -c model_4000.pt -g 20 --stiffness
        uv run python -m learning_fc_mjlab.evaluate_sweep -a baseline --video --video-goal 0.75
        uv run python -m learning_fc_mjlab.evaluate_sweep -a baseline --fixed-kappa 0.5 --goal-max-by-fmax
    """
    if fixed_kappa is not None and not (0.0 <= fixed_kappa <= 1.0):
        raise typer.BadParameter("--fixed-kappa must be in [0, 1]")
    if goal_max_by_fmax and fixed_kappa is None:
        fixed_kappa = 0.5
        print(
            "[INFO] --goal-max-by-fmax requested without --fixed-kappa; "
            "using reference-style default kappa=0.5."
        )

    env = _make_env(
        device,
        render_mode="rgb_array" if video else None,
        video_width=video_width,
        video_height=video_height,
        seed=seed,
    )
    goal_low, goal_high = FGOAL_RANGE
    if goal_max_by_fmax:
        assert fixed_kappa is not None
        goal_high = _goal_upper_from_kappa(fixed_kappa)
        print(
            "[INFO] goal upper bound adjusted by fixed kappa: "
            f"kappa={fixed_kappa:.2f}, goal_high={goal_high:.4f}"
        )
    goals_arr = np.round(np.linspace(goal_low, goal_high, num=goals), 4)
    roll_arr = np.round(
        np.linspace(goal_low, goal_high, num=rollout_goals),
        4,
    )

    rl_policy: Policy | None = None
    baseline_policy: Policy | None = None

    if agent in ("baseline", "both"):
        baseline_policy = ForcePIController(env)

    if agent in ("trained", "both"):
        rl_policy = _load_policy(env, checkpoint, wandb_run_path, wandb_checkpoint_name)

    summary = run_evaluation(
        env, rl_policy, baseline_policy, Path(output_dir),
        goals_arr, roll_arr,
        stiffness_sweep=stiffness,
        n_kappas=kappas,
        tag=tag,
        record_video=video,
        video_goal=video_goal,
        video_fps=video_fps,
        fixed_kappa=fixed_kappa,
    )
    if seed is not None:
        summary["seed"] = seed
    if fixed_kappa is not None:
        summary["fixed_kappa"] = fixed_kappa
    summary["goal_range_used"] = [float(goal_low), float(goal_high)]
    summary["goal_max_by_fmax"] = goal_max_by_fmax
    env.close()
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()
