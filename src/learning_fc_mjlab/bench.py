"""Simple throughput benchmark for Mjlab-Gripper-Tactile-v0."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

import wandb

from . import TASK_ID, make_env


def _init_wandb_run(
    *,
    project: str,
    name: str,
    job_type: str,
    config: dict[str, Any],
):
    """Initialize wandb and continue locally when remote logging is unavailable."""
    try:
        return wandb.init(
            project=project,
            name=name,
            job_type=job_type,
            config=config,
        )
    except Exception as exc:  # pragma: no cover - defensive fallback
        print(
            f"[WARN] wandb init failed, continuing without remote logging: {exc}"
        )
        return None


def main() -> None:
    """CLI 入口：运行 Mjlab-Gripper-Tactile 吞吐量基准测试。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--wandb-project", default="learning_fc_mjlab")
    parser.add_argument("--wandb-name", default="bench")
    parser.add_argument("--output-dir", default="artifacts/bench")
    args = parser.parse_args()

    run = _init_wandb_run(
        project=args.wandb_project,
        name=args.wandb_name,
        job_type="benchmark",
        config={
            "task_id": TASK_ID,
            "num_envs": args.num_envs,
            "steps": args.steps,
            "device": args.device,
        },
    )

    env = make_env(play=False, device=args.device, num_envs=args.num_envs)
    observations, _ = env.reset()
    del observations

    action_dim = env.action_manager.total_action_dim
    torch.cuda.synchronize() if args.device.startswith("cuda") else None
    start = time.perf_counter()
    for _ in range(args.steps):
        action = (
            2 * torch.rand((env.num_envs, action_dim), device=env.device) - 1
        )
        env.step(action)
    torch.cuda.synchronize() if args.device.startswith("cuda") else None
    elapsed = time.perf_counter() - start

    steps_per_second = (args.num_envs * args.steps) / max(elapsed, 1e-6)
    metrics = {
        "bench/steps_per_second": steps_per_second,
        "bench/elapsed_s": elapsed,
        "bench/iteration_time_s": elapsed / max(args.steps, 1),
        "bench/num_envs": args.num_envs,
        "bench/steps": args.steps,
    }
    if args.device.startswith("cuda"):
        metrics["bench/max_memory_mb"] = torch.cuda.max_memory_allocated() / (
            1024 * 1024
        )

    if run is not None:
        run.log(metrics)
        run.summary.update(metrics)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "throughput.json"
    output_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    env.close()
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
