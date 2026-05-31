# 当前项目 `learning_fc_mjlab` 的 RL 设置与基线模型

> 对标参考项目 `learning_fc` 的 mjlab 迁移实现，技术栈：`mjlab + rsl_rl + MuJoCo (Warp)`。

---

## 一、任务：力控制 (Gripper-Tactile)

### 1.1 环境概述

| 属性 | 值 |
|---|---|
| 任务 ID | `Mjlab-Gripper-Tactile-v0` |
| 环境类 | `ManagerBasedRlEnv` (mjlab 框架) |
| 训练并行度 | 1024 envs (GPU Warp) |
| 评估并行度 | 1 env |
| 仿真步长 | 0.002 s |
| Decimation | 20 → 策略步长 0.04 s |
| 训练 Episode 长度 | 4.0 s (= 100 steps) |
| 评估 Episode 长度 | 6.0 s (= 150 steps) |
| 自动 Reset | 训练时 `True`，评估时按需设为 `False` |

### 1.2 动作空间

- **类型**：`RelativeJointPositionActionCfg` (位置增量控制)
- **维度**：2（`finger_joint_l`, `finger_joint_r`）
- **范围**：[-1, 1] → 映射到 [-dq_max, dq_max] = [-0.003, 0.003] rad
- -1 = 全速闭合，+1 = 全速张开

### 1.3 观测空间

**Actor 单帧**（14 维）：

| 观测项 | 含义 | 维度 |
|---|---|---|
| `joint_pos` | 关节位置，归一化到 [-1, 1] | 2 |
| `joint_vel` | 关节速度，归一化到 [-1, 1] | 2 |
| `force` | 接触力 `‖f‖` 每 pad 取模长再跨 pad 求和 | 2 |
| `force_delta` | 力误差 = 目标力 - 力 | 2 |
| `in_contact` | 当前是否接触 | 2 |
| `had_contact` | 是否曾经接触 | 2 |
| `action` | 上一帧动作 | 2 |

**Frame Stack**：`k = 3`（历史 3 帧堆叠后展平 → 42 维）。

**Critic 额外**：`object_velocity`（物体 y 方向速度，1 维 → 单帧 15 维 → frame stack 后 45 维）。

### 1.4 接触力获取

```
ContactSensorCfg(primary=pad_geoms, secondary="object_geom", reduce="netforce")
  → 每个 pad 返回世界坐标系下的净接触力 [fx, fy, fz]
  → 取模长 ‖f‖ = sqrt(fx² + fy² + fz²)
  → 跨 5 个 pad 求和 → 单指总接触力大小
  → × force_scale (刚度相关缩放因子)
  → + 高斯噪声 (std=0.013)
```

**为何用 `‖f‖` 而非 `sum(fx+fy+fz)`**：debug 发现 pad 接触力在世界系下分量可能符号相反（左指 fx 为主、右指 -fx 为主），`sum` 会正负抵消。`‖f‖` 取模长不受方向影响，且与参考项目的心智模型一致（"总接触力大小"）。

---

## 二、奖励函数

5 项加权求和，权重由 Curriculum 动态调整：

| 奖励项 | 权重 | 训练初值→终值 | 公式 |
|---|---|---|---|
| `force_tracking` | `rf_scale` | 4.0 → 12.0 | `1 - 2*tanh(mean(\|fgoal-f\|) / fgoal)`，仅接触后生效 |
| `contact` | `co_scale` | 1.0 (固定) | `mean(in_contact)` |
| `object_proximity` | `rp_scale` | 1.0 (固定) | 手指到物体距离的启发式奖励 |
| `object_motion` | `ro_scale` | 0.0 → -10.0 | `|obj_vy| > OV_MAX` 时罚 -1 |
| `action_change` | `ra_scale` | 0.0 → -3.0 | L1 范数 `sum(abs(action - prev_action))` |

```
总奖励 = rf*r_force + co*r_contact + rp*r_prox + ro*r_obj + ra*r_act
```

---

## 三、域随机化

每次 reset 随机化以下参数：

| 参数 | 初值范围 (Curriculum) | 终值范围 | 含义 |
|---|---|---|---|
| `wo` | [0.020, 0.025] | [0.015, 0.035] | 物体宽度（圆柱半径） |
| `oy` | [0.0, 0.0] | [-0.04, 0.04] | 物体 y 向偏移 |
| `fgoal` | — | [0.05, 1.0] | 目标力（始终随机） |
| `kappa` | — | [0.0, 1.0] | 物体刚度（0=硬 → 1=软） |
| Robot PD gains | — | kp: [0.9, 1.1] × default | 执行器比例增益缩放 |
| Robot effort limits | — | [0.8, 1.1] × default | 执行器力矩限制缩放 (startup 仅一次) |
| 观测噪声 | — | σ_q=0.000027, σ_f=0.013 | 关节位置和力的高斯噪声 |

`kappa` 联动修改 `solref`/`solimp`（硬端→软端线性插值）和 `force_scale = M_RANGE[0] + (1-kappa)*(M_RANGE[1]-M_RANGE[0])`。

---

## 四、Curriculum 学习

通过 `force_control_curriculum` 类实现，在 75% 总训练样本处到达终值：

| 参数 | 初值 | 终值 | 调度逻辑 |
|---|---|---|---|
| `rf_scale` | 4.0 | 12.0 | `alpha * (12-4) + 4` |
| `ro_scale` | 0.0 | -10.0 | `alpha * (-10-0) + 0` |
| `ra_scale` | 0.0 | -3.0 | `alpha * (-3-0) + 0` |
| `wo_range` | (0.02, 0.025) | (0.015, 0.035) | 分段线性 |
| `oy_range` | (0, 0) | (-0.04, 0.04) | 分段线性 |

**基准**：`CURRICULUM_TOTAL_ENV_SAMPLES = 4,000,000`，`STOP_FRACTION = 0.75`。
**alpha**：`min(total_samples / (0.75*4M), 1.0)`，在 3M 样本处到达 1.0。

Play 模式（评估）时 curriculum 禁用，所有参数固定为终值。

---

## 五、RL 训练配置 (PPO)

| 参数 | 值 |
|---|---|
| 算法 | PPO (rsl_rl) |
| 网络架构 | 2×256 MLP, ELU 激活 |
| 分布 | Gaussian, init_std=1.0, scalar std |
| 观测归一化 | True |
| 学习率 | 3e-4 (adaptive schedule) |
| PPO Clip | 0.2 |
| Entropy coef | 0.02 |
| GAE (γ, λ) | 0.99, 0.95 |
| Desired KL | 0.01 |
| Max grad norm | 1.0 |
| Epochs / Mini-batches | 5 / 4 |
| Steps per env | 48 |
| Max iterations | 4000 |
| 总步数 | 48 × 1024 × 4000 ≈ **196M** |
| Logger | wandb (project: `learning_fc_mjlab`) |
| Checkpoint 保存 | 每 50 iterations |

---

## 六、基线模型

### 6.1 ForcePIController（三阶段 PI 力控制器）

对标参考项目的 `ForcePI`，参数完全一致：

| 参数 | 值 | 说明 |
|---|---|---|
| `kp` | 0.18 | 比例系数 |
| `ki` | 1.13 | 积分系数 |
| `stiffness` | 160.0 | 力→位置变换系数 |
| `closing_vel` | 0.02 | 闭合速度（对标 ×5 后的效果 → action=-1.0） |

**三阶段**：
1. **闭合阶段**：两指以 `action=-1.0`（全速）闭合，直到检测到接触（`|force| > 0.05`）
2. **等待力闭合**：已接触的手指等待，未接触的继续闭合
3. **PI 力控**：两指均接触后进入 PI 控制
   - `delta_f = fgoal - force_abs`（逐指计算）
   - `delta_q = delta_f / stiffness`
   - 积分项：`error_integral += mean(delta_q) * dt`
   - 修正：`correction = kp * mean(delta_q) + ki * error_integral`
   - 动作：`action = -correction / DQ_MAX`（correction>0 → 力不足 → 闭合）

当前跟踪效果：
```
goal=0.10  f≈0.17  err≈0.07
goal=0.30  f≈0.59  err≈0.29 (PI 积分 windup)
goal=0.60  f≈0.61  err≈0.01 (精确)
goal=0.90  f≈1.00  err≈0.10
```

### 6.2 基线评估工具

- **`evaluate_sweep.py`**：基于 typer 的 CLI，支持：
  - 多目标力点 baseline 对比散点图
  - 6 面板 rollout 时序图
  - 刚度鲁棒性 sweep
  - JSON 数据导出
  - `scienceplots` 绘图样式
- **`baselines/force_pi.py`**：ForcePI 独立 CLI 入口

---

## 七、与参考项目的关键差异

| 维度 | 参考 `learning_fc` | 当前 `learning_fc_mjlab` |
|---|---|---|
| **框架** | SB3 + gymnasium | mjlab + rsl_rl |
| **并行度** | 6 envs (CPU) | 1024 envs (GPU Warp) |
| **训练量** | 4M steps | ~196M steps |
| **网络** | 2×64 | 2×256 ELU |
| **Episode** | 200 steps (8s) | 100 steps (4s) |
| **观测** | Frame Stack 3 (39D) | Frame Stack 3 (42D actor) |
| **接触力** | `sum(c_ft[:3])` | `‖f‖` per pad 求和 |
| **传感器** | `mj_contactForce` 手动遍历 | `ContactSensorCfg` 程序化注入 |
| **Curriculum** | `ParamSchedule` + callback | `CurriculumTermCfg` |
| **域随机化** | qinit, biasprm, stiffness | PD gains, effort limits, stiffness |
| **位置控制任务** | 有 (`GripperPosEnv`) | 未迁移 |
| **真机接口** | 有 (`robot/`) | 未迁移 |

---

## 八、项目文件结构

```
src/learning_fc_mjlab/
├── __init__.py              # 任务注册, make_env()
├── cli.py                   # mjlab CLI 入口
├── bench.py                 # 吞吐量基准测试
├── evaluate_sweep.py        # 多目标力点 sweep + 图表 (typer + scienceplots)
├── baselines/
│   ├── force_pi.py          # ForcePIController, rollout_policy
│   └── __init__.py
├── tasks/gripper_tactile/
│   ├── constants.py         # 任务常量 (40 参数)
│   ├── env_cfgs.py          # ManagerBasedRlEnvCfg 构建
│   ├── rl_cfg.py            # PPO runner 配置
│   ├── robot_cfg.py         # 机器人实体定义
│   ├── object_cfg.py        # 物体实体定义 (程序化 MJCF)
│   └── mdp/
│       ├── observations.py  # force_control_state + 14 个观测项
│       ├── rewards.py       # 5 个奖励函数 + all_sub_rewards
│       ├── events.py        # reset_scene + DR 事件
│       ├── curriculums.py   # 5 参数线性 Curriculum
│       └── metrics.py       # force_error, closure_success, displacement
├── assets/
│   ├── franka_force.xml     # 参考项目原版 XML (无 sensor 标签)
│   └── meshes/              # STL/OBJ 网格
└── logging/                 # (已移除)
```
