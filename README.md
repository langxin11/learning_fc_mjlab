# learning_fc_mjlab

`learning_fc` 的 `mjlab` 迁移版，目标是优先提升接触丰富双指力控任务的仿真训练吞吐。

## 主要入口

```bash
# 安装（依赖本机已有 ../mjlab 仓库）
uv sync

# 训练
uv run train Mjlab-Gripper-Tactile-v0

# 播放 / 从 wandb run 恢复
uv run play Mjlab-Gripper-Tactile-v0 --wandb-run-path your-org/project/run-id
uv run play Mjlab-Gripper-Tactile-v0 --agent baseline

# ForcePI 基线
uv run python -m learning_fc_mjlab.baselines.force_pi

# 吞吐 benchmark
uv run python -m learning_fc_mjlab.bench --num-envs 512 --steps 200

# 策略评估 / 诊断视频
uv run python -m learning_fc_mjlab.evaluate_sweep --wandb-run-path your-org/project/run-id
uv run python -m learning_fc_mjlab.evaluate_sweep --agent baseline
uv run python -m learning_fc_mjlab.evaluate_sweep --agent baseline --video --video-goal 0.75
```

## 说明

- 依赖本机并列目录 `../mjlab` 作为开发路径依赖。
- 训练默认使用 `wandb` 记录配置、指标和 checkpoint。
- 当前阶段只实现 `Mjlab-Gripper-Tactile-v0`。

## 开发规范

### pre-commit

```bash
uv sync --group dev
uv run pre-commit install
uv run pre-commit run --all-files
```

### Python 风格

- 代码格式和导入顺序由 `ruff format` 与 `ruff check` 统一处理。
- 行宽默认限制为 `80`，尽量贴近 Google Python Style Guide 中文版。
- 新增 docstring 按 Google 风格编写：
  - 首行写简短摘要。
  - 需要时补充 `Args:`、`Returns:`、`Raises:`。
  - 中文说明优先，术语和代码标识保持英文原文。
- `pre-commit` 当前强制执行的是格式、导入和基础静态检查；
  Google 风格的 docstring 约定已在 `ruff` 配置中声明，后续新增规则时可
  继续收紧。
