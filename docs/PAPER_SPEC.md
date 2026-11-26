# 论文规格转录（PAPER_SPEC）

来源：Liao, Shao, Long, Zakka, Horowitz, Abell, Sreenath，*SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*，arXiv:2610.28480v2，CoRL 2026 Oral。

本文件只做两件事：把论文里**可核对**的数值/协议逐条列出，并标注**官方代码里对应哪一行**。标记：
**[论文]** 论文明确给出；**[代码]** 官方代码里的实现；**[本机]** 本机复现时的取值。

符号：带帽的是世界模型预测量（ŝ、r̂、d̂）。

---

## 1. 问题设定

| 项 | 内容 | 出处 |
|---|---|---|
| 形式 | 目标条件 POMDP；确定性策略 `a_t = π_θ(o_t, g_t)` | [论文] §3.1 |
| 动作 | 归一化关节设定点：`q_sp = α a_t + q⁰`，PD 增益很低（设定点≈力矩代理） | [论文] App. A |
| 回报 | 软存活权重 `c_{t+1} = c_t (1 − d_{t+1})`，`J = E[Σ γ^t c_t r_{t+1}]` | [论文] §3.1 |
| 终止 | 仿真给硬终止 `d ∈ {0,1}`；世界模型预测 `d̂ ∈ [0,1]` | [论文] §3.1 |

---

## 2. 状态、目标、观测的维度（本机实测与论文一致）

| 量 | 维度 | 拆解 | 证据 |
|---|---|---|---|
| 全状态 `s` | **71** | `13 + 2×29` = 根部 7（pos 3 + quat 4）+ 根部速度 6 + 关节 29 + 关节速度 29 | 启动日志 `State Dim: 71` |
| 表示状态 `rep_state` | **68** | 71 去掉根部 3 维世界位置（改成航向规范化 + 相对项） | `Representation: gencoord (full=71, rep=68, pred=35)` |
| 预测维 `prediction` | **35** | `6 + 29` = 根部 6 维增量 + 29 关节 | 同上 |
| 仿真上下文 `ξ` | **33** | 11 个环境 × 3 维：`foot_friction / base_com / encoder_bias` | `Sim Context: 33 dim` |
| 观测 `o` | **93** | 关节位置 29 + 关节速度 29 + 基座角速度 3 + 投影重力 3 + 上一动作 29 | `mjlab` tracking obs，sm 侧删掉了 `base_lin_vel` |
| 历史 | 10 帧 | 论文 Table A.1 | [论文] App. A |
| 目标 `g` | **670** | 未来 10 帧 × (关节位置 29 + 关节速度 29) = 580，**+** 相对位置 3×10 = 30，**+** 相对朝向 6×10 = 60 | 启动日志 `Goal Dim: 670` |

> actor 实际吃 `670 − 30 = 640`（`actor_goal_dim(num_goals) = num_goals − 30`，`representations.py:99-111`），因为相对位置的前 3 维与当前帧重合。

---

## 3. 奖励（8 项，权重与标准差）

| 项 | 权重 | std / 说明 |
|---|---|---|
| `motion_global_root_pos` | 0.5 | 0.3 |
| `motion_global_root_ori` | 0.5 | 0.4 |
| `motion_body_pos` | 1.0 | 0.3 |
| `motion_body_ori` | 1.0 | 0.4 |
| `motion_body_lin_vel` | 1.0 | 1.0 |
| `motion_body_ang_vel` | 1.0 | 3.14 |
| `action_rate_l2` | −0.1 | — |
| `joint_limit` | **−2.0**（mjlab 默认 −10） | 论文口径 |

- 参数表：`mjlab_research/src/mjlab/tasks/tracking/tracking_env_cfg.py:209-254`（[代码]）
- 真仿真实现（不可微）：`mjlab_research/src/mjlab/tasks/tracking/mdp/rewards.py:26/44/80`，形式 `weight * exp(-err²/std²)`
- **可微副本**（世界模型训练用）：`supermimic/src/supermimic/utils/tracking_reward.py:44`
  ```
  reward = Σ_i w_i · exp(-err_i / std_i)
  return  dt * (reward − 0.1·action_rate − 2.0·joint_limit),  dt = 0.02
  ```
  调用链：`representations.py:410 compute_wm_reward_from_reference` → `:428 tracking_reward` → `envs/world_model_env.py:94`
- 与 mjlab 的差别只有两处（`tasks/env_cfgs.py:193-194`）：`pop("self_collisions")`、`joint_limit.weight = -2.0`。

**单项上限 = 权重 × dt**，所以每步最大奖励 `5.0 × 0.02 = 0.1`，130 帧满分的 `Σ = 13.0`——这就是评测分母的来源（见 §6）。

---

## 4. 终止

4 项（`terminations.py`）：

| 项 | 阈值 |
|---|---|
| `anchor_pos` | 锚点高度偏差 |
| `anchor_ori` | 倾斜角 |
| `ee_body_pos` | 末端执行器（**PPO 侧要对齐时删掉**） |
| `motion_end` | clip 放完，`time_out=True`（不算失败） |

官方 sm 配置用 **`pelvis`** 作锚点（`env_cfgs.py`：`commands["motion"].anchor_body_name = "pelvis"`），mjlab 默认是 `torso_link`——PPO 对照时必须改，否则锚点不同、分数不可比。

---

## 5. 域随机化（ξ，3 项）

| 项 | 范围 | 出处 |
|---|---|---|
| `foot_friction` | ±0.45 | `supermimic/src/supermimic/sim_context.py:20-22` |
| `base_com` | ±0.025–0.05 m | 同上 |
| `encoder_bias` | ±0.01 | 同上 |

mjlab 默认还有 `push_robot`；**论文口径没有**，PPO 侧要删。

观测噪声（`PROPRIO_NOISE_HALF_WIDTHS`）：gravity ±0.05、ang_vel ±0.2、joint_pos ±0.01、joint_vel ±0.5，评测时关掉（`enable_corruption=False`）。

---

## 6. 评测协议（Appendix F）

```
normalized return = Σ_{t<T} reward_t / (T × Σ positive weights × dt)
```

- 每条 clip 只播一次，从第 0 帧开始（`sampling_mode = "start"`）；
- 确定性动作、无观测噪声、无域随机化；
- 一个 episode 在训练终止条件触发时算 **failure**（早停的回合因此得分低）；
- 本机：`T = 130`、`Σ positive weights = 5.0`、`dt = 0.02` → **分母 13.0**。

实测：`0.8345 ± 0.0125`（20 回合），论文 Fig. 4a 的 1×H100 1.2 h 是 0.82。

---

## 7. 训练超参（论文 vs 本机）

| 项 | 论文 | 本机（6 GB） |
|---|---|---|
| 迭代数 | 100k+ | 40000 步（2 h 55 m） |
| 并行环境 | 4096（PPO-Sim 8192） | **1024** |
| BPTT horizon | 32（配 critic 时 16 ≈ 32） | 16 |
| UTD | 0.4 | 保持默认 |
| γ / TD(λ) | 0.99 / 0.95 | 保持默认 |
| WM batch | 2048 × 10 | **1024 × 4** |
| policy batch | 4096 | **1024** |
| buffer | 1000 步 | **500** 步 |
| 学习率 | 余弦衰减 | 保持默认（跑不到衰减尽头） |

**训练预算的单位是"环境步"**：40000 步 × 1024 环境 × 20 ms = 819,200 env-step，这是 SuperMimic 的 `max_iterations` 含义。别和 PPO 的"迭代"（每迭代 24 步 × 1024 环境）混为一谈。

---

## 8. 论文关键结果（对照用）

| 基准 | 论文 | 本机 |
|---|---|---|
| BONES-SEED 全量（129,514 条） | 1×H100 3 h → >0.90，失败 25；2×H100 9.8 h → 0 失败 | 未做（无 gated 数据、无算力） |
| LAFAN1 40 clip | 1.2 h → 0.82 | 未做 |
| **单条 Webster（本仓库）** | 未单独报告 | **2 h 55 m → 0.8345，失败 0** |
| 世界模型 8 步开环误差 | 0.007–0.011 | 未单独测 |
| PPO-Sim（controlled） | 18 h 内 → 0.60 / 0.70 / 0.72（1/4/8 卡，8192 envs） | 7 h 03 m → **0.5802**（1 卡，1024 envs） |

---

## 9. 论文未指明、由代码/本机决定的事项

| # | 论文没说的 | 官方代码的选择 | 影响 |
|---|---|---|---|
| U1 | 状态向量含哪些量 | 71 维（pos+quat+vel+qpos+qvel） | 决定 WM 输入 |
| U2 | α（动作缩放） | `0.25 × effort / stiffness`（`g1_constants.py`） | 影响探索幅度 |
| U3 | 目标帧起点 | 当前帧起未来 10 帧 | goal 670 |
| U4 | 世界模型输入是否规范化 | 航向规范化（heading-canonical） | 泛化 |
| U5 | WM 的积分方式 | 半隐式：`q_{t+1} = q_t + (v_t + c·Δv)dt` | 稳定性 |
| U6 | 观测头如何得到刚体量 | 解析 FK（`forward_kinematics`） | 与仿真对齐 |
| U7 | episode 长度 | clip 长度（130 帧） | 分母口径 |
| U8 | 是否用 critic | 默认 `ActorCriticCfg` | 显存/效果折中 |