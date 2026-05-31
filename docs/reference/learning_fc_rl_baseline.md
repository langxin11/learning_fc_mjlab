# 参考项目 `learning_fc` 的强化学习任务设置与基线模型

> 基于 Lach et al. 2024 IROS《Zero-Shot Transfer of a Tactile-based Continuous Force Control Policy from Simulation to Robot》官方代码的现代化复现。
> 参考项目路径: `/home/xiaodaliang/Projects/learning_fc`

---

## 一、任务概述

**核心目标**：在 MuJoCo 仿真中训练基于触觉的连续力控策略，实现从仿真到真机的零样本迁移。

项目定义了两个 Gymnasium 任务环境：

| 环境 | 类 | 控制目标 |
|---|---|---|
| **力控制** | `GripperTactileEnv` | 控制二指夹爪的**接触力**达到期望力 `fgoal` |
| **位置控制** | `GripperPosEnv` | 控制夹爪**开合位置**达到期望位置 `qgoal`（无物体场景） |

两者均继承自基类 `GripperEnv` (`src/learning_fc/envs/gripper_env.py:39`)。

---

## 二、RL 任务设置

### 2.1 环境基础：MuJoCo 二指夹爪

- **自由度**：2 DoF（左右两指各 1 个 prismatic joint）
- **MuJoCo 模型**：`assets/franka_force.xml`（含物体的力控场景）或 `assets/pal_force.xml`（部分实验使用）
- **仿真频率**：`frame_skip=20`，渲染 25 fps
- **动作频率**：每步执行 20 个 MuJoCo 步

### 2.2 控制模式 (ControlMode)

定义在 `src/learning_fc/enums.py:9-11`：

| 模式 | 行为 |
|---|---|
| **`Position`** (`"pos"`) | 动作直接映射为期望手指角度 (0 ~ 0.045 rad) |
| **`PositionDelta`** (`"pos_delta"`) | 动作映射为位置增量 (默认 ±0.003 rad/step) |

> **论文及大多数实验使用 `PositionDelta` 模式**。

### 2.3 观测空间 (Observation)

**可用观测元素**（`src/learning_fc/enums.py:14-30`）：

| 观测符号 | 含义 | 维度 |
|---|---|---|
| `Pos` (`q`) | 关节位置 | 2 |
| `Vel` (`qdot`) | 关节速度 | 2 |
| `Des` (`qdes`) | 期望关节位置 | 2 |
| `Force` (`f`) | 接触力 | 2 |
| `FDot` (`fdot`) | 力变化率 | 2 |
| `Action` (`act`) | 上一步动作 | 2 |
| `PosDelta` (`dq`) | 位置误差 (qdes - q) | 2 |
| `ForceDelta` (`df`) | 力误差 (fgoal - f) | 2 |
| `InCon` | 当前是否接触 (二值) | 2 |
| `HadCon` | 是否曾经接触 (二值) | 2 |
| `ObjVel` (`obj_vel`) | 物体 y 向速度 | 1 |

**预定义观测配置**（`src/learning_fc/enums.py:32-72`）：

| 配置名 | 元素 | 总维度 | 用途 |
|---|---|---|---|
| `Q_DQ` | Pos + PosDelta | 4 | 位置控制默认 |
| `DF` | ForceDelta | 2 | 最小力控 |
| `F_DF` | Force + ForceDelta | 4 | 力控默认 |
| `Q_F_DF` | Pos + Force + ForceDelta | 6 | 加入位置信息 |
| `Q_F_DF_IN_HAD` | 上述 + InCon + HadCon | 10 | 加入接触状态 |
| `Q_VEL_F_DF_IN_HAD_ACT` | 上述 + Vel + Action | 13 | **主训练脚本推荐** |

所有观测值通过 `_enum2obs()` 归一化到 `[-1, 1]`。

**观测噪声**（默认值）：
- `noise_q = 0.000027`（关节位置噪声 std）
- `noise_f = 0.013`（接触力噪声 std）

### 2.4 动作空间

- **类型**：连续，2 维 `[-1, 1]`
- 在 `PositionDelta` 模式下，内部 rescale 到 `[-dq_max, dq_max]`（默认 ±0.003 rad）
- 通过 `_make_action()` 映射为 MuJoCo `data.ctrl` 中左右的 actuator 命令
- 可选 `action_bias`：当某指已接触时，对其动作施加 0.7~1.0 的衰减因子（安全性）

### 2.5 力控任务奖励函数

定义于 `GripperTactileEnv._get_reward()` (`src/learning_fc/envs/gripper_tactile_env.py:157-165`)，由多个子项线性加权求和：

| 奖励项 | 权重参数 | 含义 | 主训练初值 | 主训练终值 |
|---|---|---|---|---|
| `r_force` | `rf_scale` | 力跟踪精度：`1 - 2*tanh(|fgoal-f|/fgoal)`，仅接触后生效 | 4.0 | 12.0 |
| `r_contact` | `co_scale` | 接触获取奖励：两指平均接触状态 | 1.0 | 1.0 |
| `r_obj_pos` | `ro_scale` | 物体位移惩罚：物体 y 速度 > `ov_max` 时罚 -1 | 0.0 | 10.0 |
| `r_obj_prox` | `rp_scale` | 手指靠近物体奖励：距离启发式 | 1.0 | 1.0 |
| `r_act` | `ra_scale` | 动作平滑性惩罚：相邻动作差的 L1 范数 | 0.0 | 3.0 |
| `r_ah` | `ah_scale` | 接触后大动作惩罚：接触指动作 > `ah_max` 时罚 -1 | 0.0 | 0.0 |

```
总奖励 = r_force + r_contact + r_obj_pos + r_obj_prox + r_act
```

**力跟踪精度核心公式** (`rforce()`, 第 236-238 行)：
```python
ferr = np.mean(np.abs(fgoal - forces)) / max(fgoal, 1e-6)
return 1 - (2 * np.tanh(ferr))
```

### 2.6 域随机化 (Domain Randomization)

每次 `reset()` 执行（`gripper_tactile_env.py:176-235`）：

| 参数 | 含义 | 随机化范围 |
|---|---|---|
| `wo` | 物体宽度 (几何尺寸) | `[0.01, 0.035]` |
| `oy` | 物体 y 向偏移 | 受 `q_max - wo` 和 `wo - 2*xi_max` 约束 |
| `fgoal` | 目标力 | `[fgoal_min, fgoal_max]` (= `[0.05, 1.0]` 归一化) |
| `kappa` | 物体刚度 (可选) | 0 (硬) ~ 1 (软)，`randomize_stiffness=True` 时启用 |
| `biasprm` | 执行器 bias (可选) | `[-100, -13] ~ [-100, -6]` |
| `qinit` | 关节初始位置 | `[0, qinit_range]` |

**刚度变化** (`change_stiffness(kappa)`) 同时联动调整：
- 力缩放 `f_m`：`[0.5, 5]` (M_RANGE)
- 接触求解宽度 `solimp[2]`：`[0.003, 0.01]` (WIDTH_RANGE)
- 目标力上限 `fgoal_max` = `0.97 * fmax`

### 2.7 Curriculum 学习（主训练脚本）

主训练脚本 (`experiments/train/train_model.py`) 使用 `ParamSchedule` 对 5 个参数做线性插值，在 **75% 总步数 (3M/4M)** 处到达终值：

| 参数 | 初值 | 终值 | 调度目的 |
|---|---|---|---|
| `ro_scale` | 0.0 | 10.0 | 逐渐增加物体位移惩罚 |
| `ra_scale` | 0.0 | 3.0 | 逐渐增加动作平滑性惩罚 |
| `rf_scale` | 4.0 | 12.0 | 逐渐增加力跟踪精度奖励权重 |
| `wo_range` | `[0.02, 0.025]` | `[0.015, 0.035]` | 逐渐扩大物体宽度随机化 |
| `oy_range` | `[0.0, 0.0]` | `[-0.04, 0.04]` | 逐渐扩大物体位置随机化 |

`ParamSchedule` 实现（`src/learning_fc/callbacks/param_schedule.py`）：
- `start`/`stop` 可以是步数绝对值(float)或总步数比例(int)
- `get_value(t)` 做线性插值 `first_value + alpha * (final_value - first_value)`
- 通过 `ParamScheduleCallback` 在每个训练步调用 `env.set_attr(var_name, value)` 更新环境参数

### 2.8 Episode 终止条件

- 力控环境 `_is_done()` 始终返回 `False`（无 intrinsic 终止）
- 位置控制环境同上
- 实际截断由 `TimeLimit` wrapper 控制：`max_steps=200`（主训练）或 150/250/300（其他实验）

---

## 三、基线模型 (Baselines)

### 3.1 ForcePI —— 力控任务基线

`src/learning_fc/models/force_pi.py:14`

**三阶段状态机 PI 控制器**：

| 阶段 | 状态条件 | 行为 |
|---|---|---|
| **POSITION_CTRL** | 两指均未接触 | 以恒定速度 (`closing_vel=0.02`) 均速闭合 |
| **FORCE_CLOSURE** | 某一指已接触，另一指未 | 已接触指等待，另一指继续闭合 |
| **FORCE_CTRL** | 两指均已接触 | 进入 PI 力控模式 |

**PI 控制公式**（第 86-93 行）：
```
delta_f = fgoal - f              # 力误差
delta_q = delta_f / k            # 力误差 → 位置增量 (k 为物体刚度)
error_integral += delta_q * dt   # 积分项
delta_q_ = Kp * delta_q + Ki * error_integral
q_des = q - delta_q_             # 新期望位置
```

两侧手指均分位置增量（第 97 行）。

**默认参数**：
- `Kp = 0.18`（比例系数）
- `Ki = 1.13`（积分系数）
- `k = 160`（物体刚度，力→位置变换系数）
- `closing_vel = 0.02`（闭合速度）
- `q_limits = [0.0, 0.045]`

**接口**：`predict(obs, deterministic=True)` → `(action, {})`，兼容 SB3 API。内部直接读取 `self.env.q`、`self.env.force`、`self.env.fgoal`，不依赖观测——属于 oracle 级基线。

### 3.2 PosModel —— 位置控制任务基线

`src/learning_fc/models/pos_model.py:5`

**恒等观测映射控制器**：
```python
q = safe_rescale(obs[:2], [-1, 1], [0, 0.045])
deltaq = safe_rescale(obs[2:4], [-1, 1], [-0.045, 0.045])
return self._deltaq_to_qdes(q, deltaq), {}
```

- 从观测中取前 4 维（2 维关节位置 + 2 维位置误差）
- 将误差直接映射为动作输出
- 本质上是一条 straight-through 的"oracle"：观测中已经直接给出误差信号

### 3.3 StaticModel —— 极简基线

`src/learning_fc/models/static_model.py:4`

- 始终输出固定的关节位置
- 仅用于最简单的开环控制测试

---

## 四、RL 训练配置

### 4.1 算法与框架

| 项 | 值 |
|---|---|
| 算法 | **PPO** (来自 stable-baselines3 >= 2.0) |
| 策略网络 | `MlpPolicy`（连续动作空间 MLP） |
| 框架 | stable-baselines3 + gymnasium + MuJoCo |
| 也支持 | TD3、SAC、DDPG（代码有接口，论文仅用 PPO） |

### 4.2 主训练超参数

| 参数 | 值 |
|---|---|
| 总训练步数 | **4,000,000** (论文推荐) |
| 并行环境数 (`nenv`) | **6** |
| Frame Stack (`k`) | **3**（历史 3 帧堆叠后 Flatten，可捕获速度/加速度信息） |
| Episode 最大步数 | **200** |
| 网络架构 | PPO 默认 MlpPolicy (两个 64 单元的隐藏层) |
| 学习率 | PPO 默认 (3e-4) |
| GAE λ | PPO 默认 |
| Clip range | PPO 默认 |
| 调度器 | ParamSchedule (5 个参数的 Curriculum) |

**早期实验变体**：
- 2M 步、10 并行环境、`net_arch=[80, 80]`、`lr=6e-4`、`frame_stack=1~5`
- 位置控制实验：1M 步、`net_arch=[2]`（极简网络）

### 4.3 训练流程

1. `train()` wrapper (`src/learning_fc/training/train_wrapper.py:55`) 编排全流程
2. `make_env()` 创建环境并包装 `TimeLimit` + `FrameStackObservation` + `Monitor/VecMonitor`
3. `make_model()` 创建 PPO 模型并配置 Callbacks
4. `model.learn(total_timesteps, callback=callbacks)` 执行训练
5. 训练结束后自动运行 baseline comparison 评估

### 4.4 Callbacks

- **`SaveOnBestTrainingRewardCallback`**：按最佳训练奖励保存模型
- **`PeriodicSavingCallback`**：每 `timesteps/20` 步定期保存
- **`ParamScheduleCallback`**：每步更新 curriculum 参数，每 1% 总步数写入 CSV 日志
- **`WandbLoggingCallback`**：可选 W&B 日志

### 4.5 历史实验名称规律

`experiments/trainings/` 下的文件名与其实验内容对应：

| 文件 | 实验内容 |
|---|---|
| `00_obs.py` | 观测空间消融（3 种观测配置对比） |
| `01_rp.py` | 物体接近奖励权重 `rp_scale` 消融（10 个值扫描） |
| `02_k.py` | Frame stack 层数 `k` 消融（1~5） |
| `11_force_centered.py` | 纯力控训练（无接近奖励、有刚度随机化） |
| `12_obj_var.py` | 物体参数变化 + 渐进 curriculum |
| `13_no_curr.py` | 无 curriculum 对照实验 |
| `13_ah_obj_var.py` | 加入 `ah_scale` 动作惩罚的 curriculum |
| `20_pos_minimal.py` | 位置控制最小化实验 |
| `21_pos_action.py` | 位置控制 + action 观测实验 |

---

## 五、评估协议

### 5.1 力控评估 (`tactile_eval`)

`src/learning_fc/training/evaluation.py:410-506`

评估流程：
1. 加载训练好的 RL 模型 + 创建 ForcePI 基线
2. **Baseline 对比**：在 20 个等距目标力 `linspace(fgoal_min, fgoal_max, 20)` 上做确定性 rollout，画散点图比较 episode 累计奖励
3. **详细 Rollouts**：取 5 个目标力，画 6 面板图（关节位置/力/速度/动作/子奖励/累计奖励）
4. **刚度鲁棒性测试**：在 kappa=0~1 的 5 个刚度水平下测试
5. **Clean plots**：生成论文级图表（学习曲线 + 力-动作图）

### 5.2 位置控制评估 (`pos_eval`)

`src/learning_fc/training/evaluation.py:623-699`

类似力控评估，基线改用 `PosModel`。

### 5.3 真机评估

`experiments/robot/` 下通过 ROS 接口 (`src/learning_fc/robot/`) 对接真机 Franka 夹爪：

- `franka.py`：真机闭环力控
- `compare_real.py`：仿真 vs 真机轨迹对比
- `non_linear.py`：非线性力控测试

---

## 六、对本项目的参考意义

本项目 `learning_fc_mjlab` 的参考要点：

1. **环境架构**：双层继承 `GripperEnv` → `GripperTactileEnv`，基类处理通用的 joint/force 状态更新，子类处理任务特定的 reward 和 reset 逻辑
2. **基线设计**：PI 控制器作为 oracle 级对比基线，确保 RL 策略的上限有参考
3. **Curriculum 学习**：通过 `ParamSchedule` 实现参数的渐进变化，是训练的**关键设计**
4. **域随机化**：物体尺寸/位置/刚度 + 执行器参数 + 观测噪声，覆盖 sim2real gap
5. **观测设计**：Frame stack = 3 是消融实验得出的最优值，可捕获时域信息
6. **评估完备性**：多目标力点 + 多刚度水平 + 多种图表，覆盖了策略的全部性能维度
