# 实验日志（EXPERIMENTS）

按时间记录实测数据、偏离计划的决定、每个实验的结论与踩过的坑。
机器固定为：Ubuntu 20.04 / i5-13500HX / 15 GB 内存 / **RTX 4050 Laptop 6 GB (sm_89)** / 驱动 580.126.09。

---

## 2026-11-19 阶段 0：硬件盘点与可行性

**结论**：本机已有 G1 的 MJCF/URDF（`~/unitree_rl_gym`、`~/robocup_g1*`），但 mjlab 自带 29-DoF G1 资产，**不需要复用**。

盘点到的事实：

| 项 | 值 |
|---|---|
| GPU | RTX 4050 Laptop，6 GB，sm_89（与 4090 同架构，CUDA graph 可编译） |
| 驱动 | 初始 535.230.02 → 只能用到 CUDA 12.2 |
| Python | 系统 3.8.10；有 conda（`unitree-rl`、`yolo11`）、`uv 0.13.6` |
| Docker | 无 |
| 磁盘 | 198 G 中可用 78 G |
| 下载 | GitHub / PyPI / HF 直连正常，无 pip 镜像，未配 pip.conf |

**路线决定**：用**官方代码**（`HybridRobotics/supermimic`）而不是第三方复现，理由是官方代码 + 官方 mjlab fork 才是"复现"；6 GB 的问题靠缩参解决，不改算法。

---

## 2026-11-19 阶段 1：环境（4 个坑，全部实测）

### 1.1 uv 自动同步会把 torch 换掉

`uv run` 不带 `--extra cu126` 时会按 lock 的基础集重新解析，把 `torch 2.14.1+cu126` 换成 `2.15.0`（CUDA 13.2 依赖，需驱动 ≥580，本机当时 535 → 必然 `CUDA driver version is insufficient`）。

修法：`export UV_NO_SYNC=1`（uv 0.13.6 支持），或每条命令加 `--no-sync`。

### 1.2 supermimic 的 lock 默认是 CUDA 13.2 的 torch

`supermimic/uv.lock` 里 `torch 2.15.0 (registry = pypi.org)`，而 `mjlab_research/uv.lock` 的 cu126 分支是 `torch 2.14.1+cu126`。

关键细节：**`[tool.uv.sources]` 只对"直接依赖"生效**。只加 index + sources 不管用，必须在 `dependencies` 里显式加 `"torch>=2.14.0"`：

```toml
dependencies = [
  ...
  "torch>=2.14.0",
]

[tool.uv.sources]
torch = { index = "pytorch-cu126" }

[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true
```

改完 `uv lock` → `torch -> 2.14.1+cu126 | registry = https://download.pytorch.org/whl/cu126`，`nvidia-*-cu13` 全部消失。

### 1.3 warp 要驱动 580（硬门槛）

`wp.init()` 报：

```
CUDA Toolkit 13.4, Driver 12.2 (insufficient CUDA driver version!)
```

`wp.get_cuda_devices()` 返回 `[]`。根因：PyPI 的 `warp-lang` 轮子用 CUDA **13.4** 编译（`+cu12` 轮子只在 GitHub Releases）。

升级：Ubuntu focal 源里有 `nvidia-driver-580 = 580.126.09-0ubuntu0.20.04.2`。

坑：只装 `nvidia-driver-580` 会被 apt 挡回：

```
Holding Back nvidia-compute-utils-580:amd64 rather than change nvidia-compute-utils:amd64
```

因为 `nvidia-compute-utils-535` 提供了虚拟包 `nvidia-compute-utils`，apt 不肯换 provider。必须**显式点名全部 580 包**：

```bash
sudo apt-get update
sudo apt-get install -y nvidia-driver-580 nvidia-compute-utils-580 nvidia-utils-580 \
  libnvidia-gl-580 xserver-xorg-video-nvidia-580 libnvidia-cfg1-580 \
  nvidia-dkms-580 nvidia-kernel-common-580 linux-headers-$(uname -r)
```

结果：`dkms status` 两个内核都是 `580.126.09`，`nvidia-smi` 显示 `CUDA Version: 13.0`，`wp.init()` 打印 `CUDA Toolkit 13.4, Driver 13.0`，`CUDA devices: ['cuda:0']`（"NVIDIA GeForce RTX 4050 Laptop GPU (6 GiB, sm_89, mempool enabled)"），torch 2.14.1+cu126 照常可用（CUDA minor version compatibility）。

### 1.4 冒烟训练

32 环境、4 迭代，`exit 0`。关键输出：

```
[INFO] State Dim: 71, Goal Dim: 670
[INFO] Sim Context: 33 dim (['foot_friction', 'base_com', 'encoder_bias'])
[INFO] Representation: gencoord (full=71, rep=68, pred=35)
[WARN] Checkpoint artifact log/prune failed: UsageError: No API key configured
```

`Node A: 71 / 670 / 33 / 68 / 35` 与论文一致（71 = 13 + 2×29，35 = 6 + 29，670 = 580 + 30 + 60）。离线模式下 checkpoint 无法上传 wandb，但本地 `world_model.pt`/`actor.pt`/`critic.pt` 已落盘。

---

## 2026-11-19 阶段 2：参考动作（数据是最大瓶颈）

### 2.1 排除的路线

| 来源 | 结果 |
|---|---|
| Unitree 官方 HF 组织（259 个数据集） | 全是遥操作抓取/家务，无杂技动作库 |
| UniStore「数据集」 | API 实测 `count: 0`，空的；只有 72 个动作包（含 `G1-韦伯斯特前空翻`，第三方"偕作科技"，免费但需登录下载，包内结构未知） |
| BONES-SEED | 有 `flip_360` 系列 13 条，但 gated（需申请）+ 23.5 GB |
| AMASS-G1（`ember-lab-berkeley/AMASS_Retargeted_for_G1`，17,714 个 npz） | 扫完全部文件名，`flip/somersault/acrobat` **0 命中** |
| `any4hdmi-g1-extreme-motions` | 5 条，主轴是 x 轴（侧翻），倒置窗口仅 92–142°，不是前空翻 |
| 手工关键帧（`data/handmade_webster.csv`） | 9 个关键帧 + smoothstep，能看但物理上不真（起跳速度、角动量分配都是拍的），仅作对照 |

### 2.2 命中：开源真动捕

`elijahgalahad/any4hdmi-g1-omni-extreme`（HF 公开，无需登录）的 `motions/hard_webster_flip_12.npz`，其 `MOTION_INDEX.md` 标注 **"Webster flip"**（7.82 s，vmax 1.58 m/s，z 0.80 m，yaw 263°）。

格式：只有键 `qpos`，形状 `(T, 36)`，列 = `root_tx,ty,tz, root_qw,qx,qy,qz, 29×*_joint`（**四元数 wxyz 在前**），`timestep = 0.02` 即 **50 fps**，29 关节顺序与 mjlab `JOINT_NAMES` 完全一致。

量化：391 帧；绕身体 +y 累计角 5.7 s 起爬升 → 6.5 s 302° → 7.0 s 340° → 7.4 s 稳定 335°（峰值 344°）；z 0.14↔0.94；x 位移 0.87 m。

### 2.3 截取与转换

截 5.0–7.6 s（130 帧 @50 Hz，2.6 s），位置平移回原点，四元数 `wxyz → xyzw`，关节角保持弧度：

| 校验项 | 值 |
|---|---|
| shape | 130 × 36 |
| x 位移 | 0.00 → 0.51 m |
| z | 0.14 → 0.94 m |
| 四元数模长 | 1.000000 |
| 关节角范围 | −2.44 ~ 2.66 rad，**全部在 `g1.xml` 限位内** |

转换：`csv_to_npz` 有**两个坑**——

1. `--render` 是 tyro 的 bool，必须写 `--render True`（写 `--render` 会报 `Missing value for argument`）；
2. 离线模式下 `run.link_artifact(...)` 抛 `NotImplementedError`（`wandb/sdk/wandb_run.py:3031`），脚本在渲染前就退出 → **`--render` 永远拿不到视频**。

替代方案：`scripts/render_motion.py`（不依赖 wandb，逐帧 `write_root_link_pose_to_sim` + `write_joint_position_to_sim` → `mediapy`）。

另外 `--input-fps 50` 不可漏：源数据 50 Hz，默认 30 会把动作放慢 1.67 倍。

---

## 2026-11-19 阶段 3：SuperMimic 训练（2 h 55 m）

### 3.1 训练规模的决定

`should_train = num_envs / wm.num_batches / wm.batch_size / wm.horizon * replay_ratio`

按默认参数（10 / 2048 / 8 / 16）这只等于 **`num_envs / 640`**：

- 512 环境 → **一步都不训练**（WM/policy 时间全是 0.000 s，白跑 60 轮）；
- 1024 环境 + 默认 batch → `torch.OutOfMemoryError: ... 4.79 GiB memory in use`；
- 1024 环境 + `buffer 500 / wm 4×1024 / policy 1024×16` → 稳定，**3.6–3.9 GB**。

### 3.2 最终命令

```bash
UV_NO_SYNC=1 WANDB_MODE=offline MUJOCO_GL=egl uv run python src/supermimic/scripts/train.py \
  SuperMimic-GenCoord-G1 --motion-file ~/supermimic_ws/motions/webster.npz --num-envs 1024 \
  --runner.buffer-size 500 --runner.wm.num-batches 4 --runner.wm.batch-size 1024 \
  --runner.policy.batch-size 1024 --runner.policy.horizon 16 \
  --runner.max-iterations 40000 --runner.save-interval 500 --runner.log-interval 20 \
  --runner.run-name webster
```

### 3.3 实测

| 项 | 值 |
|---|---|
| 每 20 步 | ~5.0 s（WM 2.63 + policy 1.83 + collection 0.55）→ **0.26 s/步** |
| 总时长 | 18:08 → 21:03，**2 h 55 m**，40000 步 |
| 显存 | 3.6–3.9 GB / 6 GB；GPU 100%，58 ℃ |
| 产物 | `logs/SuperMimic-GenCoord-G1/2026-11-19_18-08-08/{actor.pt 38M, world_model.pt 34M, critic.pt 0.9M}` |

### 3.4 学习曲线（20 步一记）

| 步 | reward | error_joint_pos | error_anchor_rot |
|---|---|---|---|
| 0 | 0.37 | 2.90 | 1.09 |
| 2000 | 6.89 | — | — |
| 10000 | 23.45 | — | — |
| 20000 | 27.38 | — | — |
| 40000 | **29.20** | **0.4676** | **0.0415 rad (2.4°)** |

`error_anchor_rot` 是最能说明"真的翻了 360°"的量：站着不动会是 180°≈3.14 rad，实测 0.04 rad。

### 3.5 停止标准

`for step in range(cfg.max_iterations)`（`supermimic_runner.py:600`），默认 `max_iterations = 1_000_000`。我们给 40000 → 实跑 40000 步。

屏幕上"2000/2000"是 `total_it = max_iterations // log_interval`（`supermimic_runner.py:636`），**只是日志分母，不是迭代数**（我一开始说错过，此处更正）。

**没有 early stopping，没有 reward 阈值**；唯一提前退出是 Ctrl+C / OOM / 崩溃，checkpoint 每 500 步覆盖一次（会丢历史）。

---

## 2026-11-19 阶段 4：离线回放路径（官方 play.py 用不了）

`src/supermimic/scripts/play.py` 的第一个字段是必填 `wandb_path`，内部 `run = wandb.Api().run(cfg.wandb_path)` → 离线 run 直接失败。

本次新增三个离线脚本：

| 脚本 | 作用 |
|---|---|
| `scripts/play_local.py` | 读本地 `world_model.pt` + `actor.pt`，渲染 mp4（支持 `--sampling`、`--no-noise`、`--height/width/ssaa/qp/fps/steps`） |
| `scripts/play_viewer.py` | viser 网页实时查看（固定 8080 端口）；画面上半透明淡蓝的 ghost 是**世界模型预测**（`viewers.py:4` 注释 "predictions as ghost entities on top of the ground-truth simulation"），不是训练过程 |
| `scripts/play_ppo.py` | 加载 PPO checkpoint 渲染 mp4（同样的相机/分辨率/ssaa，用于严格对比） |

### 4.1 "有时成有时不成"的真正原因

`sampling_mode` 默认 `return` → 映射到 mjlab 的 `external`：重置帧从 replay 分布里**随机抽**（`mjlab/tasks/tracking/mdp/commands.py:440-452`），只有 `start` 模式固定 `frames = zeros`。

实验证据：

- `--sampling start --no-noise` 渲染 200 帧 → 第 5 帧站立、40 帧腾空前屈、70 帧完全倒置、95 帧深蹲落地、130 帧重新站起（完整 360°）；
- `--sampling external` 渲染 → **第 0/1/2 帧就是"单腿前踢"的中间姿态**，说明"这一次尝试"是从动作中途开始的。

脚本里必须同时设 `runner_cfg.sampling_mode`，否则报：

```
RuntimeError: runner sampling_mode='return' needs the motion command in 'external' mode
but the env was built with 'start'
```

次因：每次重置的物理随机化（`sim_context.py:20-22`：`foot_friction ±0.45`、`base_com ±0.025–0.05 m`、`encoder_bias ±0.01`）+ 观测噪声（`PROPRIO_NOISE_HALF_WIDTHS`：gravity ±0.05、ang_vel ±0.2、joint_pos ±0.01、joint_vel ±0.5）。

### 4.2 视频糊的三个原因

| 原因 | 修法 | 效果 |
|---|---|---|
| 固定 480×640 | `--height/--width` 默认 720/1280 | 4 倍像素 |
| 无抗锯齿 | `--ssaa 2`（渲 1440×2560 再 2×2 面积平均） | 边缘干净 |
| ffmpeg 默认压缩 | `--qp 16` | 4.6 MB/720p |

**400 帧 OOM 坑**：把 400 帧 × 1440×2560×3（≈4.4 GB）全攒在内存里 → 进程被 kill（`EXIT=137`）。改成逐帧写 `media.VideoWriter` 流式编码即可。

### 4.3 循环播放的机制

clip 只有 130 帧（2.6 s），超过就由 `commands.py:553-556` 触发：

```python
self.time_steps[ids] += 1
wrap_ids = torch.where(self.time_steps >= self.motion.time_step_total)
self._resample_command(wrap_ids)
```

→ **瞬移回第 0 帧重来**。因为数据首尾都是站立，ffmpeg scene 检测到 0 个突变点，看起来无缝。

---

## 2026-11-26 阶段 5：评测口径（Appendix F）

### 5.1 公式

```
normalized_return = Σ_{t=0..T} reward_t / (clip_len × Σ positive weights × dt)
                  = Σ reward / (130 × 5.0 × 0.02) = Σ reward / 13.0
```

早期版本漏乘 `dt`（写成 650），把分数压小 50 倍；另一个 bug 是**强行在 clip 末尾切 episode**，导致 4 个回合被判 0 分。正确做法：完全依赖环境自身边界（`terminations.py:89` 的 `motion_end` 带 `time_out=True`，环境自动 reset 回第 0 帧）。

协议：20 回合、16 环境、`sampling start`、`enable_corruption=False`、确定性动作。

### 5.2 SuperMimic 基线

| 指标 | 值 |
|---|---|
| normalized return | **0.8345 ± 0.0125**（逐回合 0.81–0.86） |
| 失败率 | **0 %** |
| 平均长度 | 129.0 / 130 |
| anchor_rot 误差 | 0.0000 rad |

和论文的 0.82 同量级 → 口径对齐。

### 5.3 逐项拆解（同一协议，8 回合）

| 奖励项 | 权重 | SuperMimic | PPO |
|---|---|---|---|
| motion_global_root_pos | 0.5 | 87.4 % | 51.4 % |
| motion_global_root_ori | 0.5 | 96.0 % | 86.2 % |
| motion_body_pos | 1.0 | 96.6 % | 92.7 % |
| motion_body_ori | 1.0 | 87.2 % | 68.2 % |
| motion_body_lin_vel | 1.0 | 81.0 % | 58.0 % |
| motion_body_ang_vel | 1.0 | 80.0 % | 56.8 % |
| action_rate_l2 | −0.1 | −0.032 | −0.051 |
| joint_limit | −2.0 | −0.002 | −0.007 |
| **合计** | | **0.8421** | **0.6309** |

---

## 2026-11-26 阶段 6：PPO 对照（7 h 03 m）

### 6.1 单位陷阱（重要）

SuperMimic 的 `max_iterations` 是**环境步**（1 步 = 1024 环境 × 20 ms）；PPO 的一迭代 = `num_steps_per_env 24 × 1024 环境`。

- SM：40000 步 × 1024 = **41 M** env-step，2 h 55 m；
- PPO：25500 迭代 × 24 × 1024 = **627 M** env-step，7 h 35 m。

所以"PPO 也跑 40000 迭代"= 983 M env-step ≈ 12.4 h，是 SM 的 1200 倍数据量。**只能按墙钟对齐**（论文也是这么比的）。

### 6.2 配置对齐（`scripts/sm_env_patch.py`）

审计 `supermimic/src/supermimic/tasks/env_cfgs.py::gencoord_env_cfg` 后改 PPO 侧 5 处：

1. `commands["motion"].anchor_body_name` → **`pelvis`**（mjlab 默认 `torso_link`）；
2. 删终止项 `ee_body_pos`（论文只留 4 项）；
3. `events` 只留 `{foot_friction, base_com, encoder_bias}`（删 `push_robot`）；
4. actor 观测删 `base_lin_vel`（157 维）；
5. 奖励：`joint_limit.weight = -2.0`、`pop("self_collisions")`；actor `(2048,1024,512,256)`、critic `(256,128)`。

对齐后：actor 157 维、critic 286 维、`1 active terms`（startup 事件）、4 个终止项。

仍无法对齐（写进报告的局限）：观测结构（SM 有 640 维目标 + 编码器）、critic 信息量、**1024 vs 论文 8192 环境**。

### 6.3 曲线

| 迭代 | 墙钟 h | 回报 | 失败率 | 存活 |
|---|---|---|---|---|
| 0 | 0.00 | 0.047 | 100 % | 18 |
| 2000 | 0.59 | 0.018 | 100 % | 11 |
| 4000 | 1.17 | 0.038 | 100 % | 38 |
| 6000 | 1.69 | 0.148 | 80 % | 72 |
| 8000 | 2.21 | 0.289 | 35 % | 103 |
| 10000 | 2.73 | 0.335 | 35 % | 102 |
| 12000 | 3.25 | 0.404 | 25 % | 108 |
| 14000 | 3.77 | 0.525 | 15 % | 113 |
| 16000 | 4.33 | 0.407 | 30 % | 100 |
| 18000 | 4.99 | 0.456 | 20 % | 108 |
| 20000 | 5.66 | 0.509 | 15 % | 122 |
| 22000 | 6.37 | 0.547 | 15 % | 114 |
| **24000** | **7.03** | **0.580** | **5 %** | **125** |
| 25500 | 7.51 | 0.531 | 20 % | 113 |

形状是**两段式**：0→8000 迭代从 0.02 到 0.40（"学会翻"），8000→24000 从 0.40 到 0.58（"翻得准"，且抖）。

### 6.4 为什么慢（机制）

- 前空翻要求"跳起来 + 收腿 + 绕轴转 360°"这组**离散发现**，PPO 的高斯探索接近随机游走；
- 训练侧 TensorBoard 显示六项奖励都只拿到上限的 7–12%，**没有单项卡住**，是六项同时差 1.5σ，难度相乘；
- SM 用可微世界模型直接反传，等于每步都有"干净梯度"，所以 41 M 样本到 0.83。

### 6.5 被截止

用户要求"十点前结束"，看门狗 `watch_ppo.py --hard-stop-at 21:40` 在 21:40:08 发 SIGTERM，停在第 25500 迭代（预算 25700），写 `media/STOP_TRIGGERED.json`（`reason: deadline`），`model_25500.pt` 完好。

---

## 复现清单（最短路径）

```bash
# 1. 驱动 ≥580；2. uv sync --extra cu126（mjlab）；3. 改 pyproject 锁 torch cu126（supermimic）
# 4. webster_real.csv → csv_to_npz --input-fps 50 → webster.npz
# 5. train.py ... --num-envs 1024 --runner.buffer-size 500 ...（见 §3.2）
# 6. eval_compare.py（Appendix F 口径）→ 期望 0.83 ± 0.02
# 7. play_local.py --sampling start --no-noise → mp4
```