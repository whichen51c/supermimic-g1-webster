# 换机器人 / 换动作（ADAPT_NEW_ROBOT_OR_MOTION）

两种改动难度差很多：**换动作 = 换一个文件**；**换机器人 = 改 6 处硬编码**。
本文每条都给出"在哪改、改成什么、怎么验证"。

---

## 第 0 部分：先分清两个坐标系

| 概念 | 来源 | 说明 |
|---|---|---|
| 参考动作 | `data/*.csv` → `*.npz` | **Unitree 广义坐标约定**：根部位置 + 根部四元数 + N 个关节角；50 Hz |
| 机器人模型 | mjlab `asset_zoo` 的 MJCF | 关节名与顺序必须与参考动作**完全一致** |

SuperMimic 的关节数是从**状态维度反推**的：
`num_joints = (full_state_dim − 13) / 2`（`representations.py:67`），而 `full_state_dim` 由环境的 obs 配置决定（G1 是 71）。所以**换机器人不需要改 SuperMimic 的算法代码**，只需要让 mjlab 那边的 obs/reward 用上新机器人。

---

## 一、换动作（同一台 G1）——最简单

### 1.1 对数据的要求

| 项 | 要求 | 出处 |
|---|---|---|
| 列数 | 3 (pos, m) + 4 (quat, **xyzw**) + N (关节角, rad) | `csv_to_npz.py::MotionLoader` |
| 关节名/顺序 | 必须与 mjlab `JOINT_NAMES` 一致（G1 是 29 个，见下） | `csv_to_npz.py` 里的 `JOINT_NAMES` 常量 |
| 采样率 | 任意，但**必须显式告诉转换脚本** `--input-fps` | 默认 30，错了动作会变慢/变快 |
| 长度 | 建议 100–400 帧（2–8 s） | 太短学不到，太长显存/时间线性涨 |
| 首尾姿态 | 建议接近（便于评测循环、重置） | 不是硬要求 |
| 关节限位 | 必须落在 MJCF 限位内 | 超限会被 physics 硬夹，动作看着"顿" |

G1 的 29 个关节（顺序即 CSV 列顺序）：

```
left_hip_pitch, left_hip_roll, left_hip_yaw, left_knee, left_ankle_pitch, left_ankle_roll,
right_hip_pitch, right_hip_roll, right_hip_yaw, right_knee, right_ankle_pitch, right_ankle_roll,
waist_yaw, waist_roll, waist_pitch,
left_shoulder_pitch, left_shoulder_roll, left_shoulder_yaw, left_elbow,
left_wrist_roll, left_wrist_pitch, left_wrist_yaw,
right_shoulder_pitch, right_shoulder_roll, right_shoulder_yaw, right_elbow,
right_wrist_roll, right_wrist_pitch, right_wrist_yaw
```
（代码里都带 `_joint` 后缀）

### 1.2 如果你手上是 `qpos` 形式的 npz（本仓库就是这么来的）

源数据是 `(T, 36)`：`root_tx,ty,tz, root_qw,qx,qy,qz, 29×关节`，四元数 **wxyz**。转成 CSV 只做两件事——**换四元数顺序**、**可选裁剪**：

```python
import numpy as np
q = np.load("hard_webster_flip_12.npz")["qpos"]      # (T, 36), 50 fps, quat = wxyz
f0, f1 = 5.0, 7.6                                     # 截取区间（秒），保持首尾站立
seg = q[int(f0 * 50):int(f1 * 50)].copy()
seg[:, :3] -= seg[0, :3]                              # 平移回原点
out = np.concatenate([seg[:, :3], seg[:, [4, 5, 6, 3]], seg[:, 7:]], axis=1)  # wxyz -> xyzw
np.savetxt("motion.csv", out, delimiter=",", fmt="%.6f")
```

### 1.3 转换 + 训练

```bash
cd ~/supermimic_ws/mjlab_research
MUJOCO_GL=egl WANDB_MODE=offline uv run python -m mjlab.scripts.csv_to_npz \
  --input-file ~/new_motion.csv --input-fps 50 --output-name new_motion
cp /tmp/motion.npz ~/motions/new_motion.npz      # 离线模式必须手动拷（见 REVIEW_LOG P6）

cd ~/supermimic_ws/supermimic && export UV_NO_SYNC=1
MUJOCO_GL=egl uv run python src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion-file ~/motions/new_motion.npz --num-envs 1024 \
  --runner.buffer-size 500 --runner.wm.num-batches 4 --runner.wm.batch-size 1024 \
  --runner.policy.batch-size 1024 --runner.policy.horizon 16 \
  --runner.max-iterations 40000 --runner.save-interval 500 --runner.log-interval 20 \
  --runner.run-name new_motion
```

### 1.4 换动作时要跟着调的三个参数

| 参数 | 为什么 | 经验 |
|---|---|---|
| `--runner.buffer-size` | 要让 buffer 至少覆盖一个完整 episode | ≥ clip 帧数 × 2；130 帧用 500 够，1000 帧用 2000 |
| `--runner.max-iterations` | 训练预算是"环境步" | 约 `clip 帧数 × 300`（130 帧 → 40000） |
| 终止阈值 | 有些动作（深蹲落地、贴地翻滚）会误触 | 见 `terminations.py`；必要时放宽 `anchor_pos` |

**多动作一起训**：`--motion-file` 支持 glob（`'~/motions/*.npz'`）或逗号分隔；多 clip 时重置采样会在 clip 间分布，`buffer-size` 要相应放大。

### 1.5 验证顺序（别跳过）

1. `render_motion.py` 渲出参考动作 → 人眼确认姿态合理（我们要看到"起手站立 → 倒置 → 落地站起"）；
2. 检查关节角范围是否在 MJCF 限位内；
3. 冒烟训练 4 迭代，看 `State Dim / Goal Dim` 是否 = `13+2N` / `580+90`；
4. 正式训练，第 2000 步看 `error_anchor_rot` 有没有开始下降（站着不动会是 3.14 附近）。

---

## 二、换机器人（G1 → H1 / 其它人形）——6 处改动

### 2.1 资产：先在 mjlab 里加机器人

```
mjlab_research/src/mjlab/asset_zoo/robots/<robot>/
  xmls/<robot>.xml        # MJCF（含 scene 级的地面/光照，或由 scene.py 提供）
  <robot>_constants.py    # PD 增益、effort limit、`<ROBOT>_ACTION_SCALE`、关键 body 名
```

要点：
- MJCF 里必须有 `floating_base_joint`（free joint），根 body 名要能在 `constants` 里引用；
- 关节名建议用 `<side>_<part>_<axis>_joint` 风格，方便按名字映射；
- `constants.py` 里定义 `STIFFNESS_*`、`EFFORT_*`、`ACTION_SCALE[n] = 0.25 × effort / stiffness`（这个 0.25 与论文一致）。

参考 G1：`mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py`。

### 2.2 `csv_to_npz.py` 的关节表是**硬编码 29 个**

```python
# mjlab_research/src/mjlab/scripts/csv_to_npz.py
JOINT_NAMES = [ "left_hip_pitch_joint", ..., "right_wrist_yaw_joint" ]
```

换机器人必须把这张表**换成新机器人的关节名、顺序与参考动作 CSV 的列顺序一致**。这一步漏改的典型症状：`KeyError` 或训练时关节全乱。

### 2.3 tracking 任务的环境配置

```
mjlab_research/src/mjlab/tasks/tracking/config/<robot>/env_cfgs.py
mjlab_research/src/mjlab/tasks/tracking/config/<robot>/rl_cfg.py
```

需要改的：

| 项 | 说明 |
|---|---|
| `robot` 资产引用 | 指向 2.1 的 XML 与 constants |
| `anchor_body_name` | 论文用 **pelvis**（sm 侧 `env_cfgs.py:166` 已强制设 "pelvis"） |
| `body_names`（body_pos/ori/vel 奖励用哪些刚体） | 人形一般用所有 link，或去掉末端 |
| 初始高度 / `init_state` | 站立姿态与默认关节角 |
| `rewards` / `terminations` 的 `SceneEntityCfg` | body 名要存在 |
| `action_scale` | 来自 constants |

### 2.4 SuperMimic 侧：派生新 cfg + 注册 task

```python
# src/supermimic/tasks/env_cfgs.py:12
-from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
+from mjlab.tasks.tracking.config.h1.env_cfgs import unitree_h1_flat_tracking_env_cfg

# :162-166
-def gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
-  cfg = unitree_g1_flat_tracking_env_cfg(play=play)
+def gencoord_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
+  cfg = unitree_h1_flat_tracking_env_cfg(play=play)
   cfg.commands["motion"].anchor_body_name = "pelvis"
```

```python
# src/supermimic/tasks/__init__.py
BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-H1"     # 换机器人
register_mjlab_task(task_id="SuperMimic-GenCoord-H1", ...)
```

维度会**自动**跟着变，不需要手改：
- `full_state_dim = 13 + 2N`（H1 是 27 DoF → 67）
- `prediction_dim = 6 + N`（→ 33）
- goal = `10 × 2N + 90`（→ 630）
- 观测 = `3 + 3 + 2N + N`（关节位置 N + 关节速度 N + 角速度 3 + 重力 3 + 上一动作 N）

**唯一要小心的**：`representations.py:67` 的 `infer_num_joints_from_state_dim` 假设 `full_state_dim = 13 + 2N`。如果你的机器人状态里还含别的东西（比如手指、腰部额外自由度已算进 N 则没问题），必须同步改这个推断。

### 2.5 检查清单

| # | 检查 | 命令/位置 | 期望 |
|---|---|---|---|
| 1 | MJCF 能加载 | `uv run python -c "import mjlab"` + 跑 `demo.py` | 不报错 |
| 2 | 关节名与 CSV 一致 | 打印 `JOINT_NAMES` 与 npz 的 `joint_names` | 完全相等 |
| 3 | 参考动作在限位内 | 读 MJCF `jnt_range` 对比 | 全在范围内 |
| 4 | 环境单步 | 冒烟 4 迭代 | `exit 0`，维度打印正确 |
| 5 | 奖励不为 0 | 看 `Policy/reward` | 第 0 步不为 0 |
| 6 | 评测分母 | `clip_len × 5.0 × 0.02` | 与 `max_per_step` 一致（换机器人权重不变） |

### 2.6 常见报错对照

| 报错 | 原因 | 修法 |
|---|---|---|
| `KeyError: 'left_hip_pitch_joint'` | 关节表没换 | 改 `csv_to_npz.py::JOINT_NAMES` |
| `size mismatch ... 71 vs 67` | env 状态维没跟着换 | 换 `env_cfgs` 的机器人配置 |
| `ValueError: unknown task 'SuperMimic-GenCoord-H1'` | 没注册 | `tasks/__init__.py` 加 `register_mjlab_task` |
| 训练能跑但动作全乱 | CSV 列顺序 ≠ `JOINT_NAMES` 顺序 | 按名字重排列 |
| 机器人一开始就摔倒 | `init_state` 高度/姿态不对，或 PD 增益太小 | 改 constants 与 `init_state` |
| 渲染只有半截身子 | 相机参数照搬 G1 | 调 `--distance`（G1 用 2.0–2.5） |

---

## 三、PPO 基线也要跟着改

`scripts/sm_env_patch.py` 里写死了 G1 的几项，换机器人时逐条检查：

| 项 | G1 的值 | 换机器人时 |
|---|---|---|
| `anchor_body_name` | `pelvis` | 换成新机器人的等效 body |
| 删掉的终止项 | `ee_body_pos` | 按新 cfg 的键名删 |
| `events` | `foot_friction / base_com / encoder_bias` | 键名要存在，否则 `KeyError` |
| actor 观测 | 删 `base_lin_vel` | 同名删除 |
| 网络规模 | actor `2048 1024 512 256`、critic `256 128` | sm 的默认值，换机器人不必改 |

---

## 四、最小改动速查

| 你只想要… | 改这些 | 不改这些 |
|---|---|---|
| 换一个动作 | `data/*.csv` + `--motion-file` | 任何代码 |
| 换成 H1 做同一个动作 | 2.1–2.4 六处 + 重定向数据 | 算法、`models.py`、`learners/` |
| 加一套奖励项 | `tracking_env_cfg.py` + `tracking_reward.py`（可微副本）+ `env_cfgs.py` | 网络 |
| 换相机/画质 | `play_*.py` 参数 | 训练 |