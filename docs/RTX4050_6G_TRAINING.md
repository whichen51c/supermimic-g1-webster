# 6 GB 显存训练手记（RTX 4050 Laptop）

机器：i5-13500HX / 15 GB 内存 / RTX 4050 Laptop **6141 MiB** / Ubuntu 20.04 / 驱动 580.126.09 / torch 2.14.1+cu126 / Python 3.13.18。

目标：在不改官方算法的前提下，用这张 6 GB 卡把 SuperMimic 完整跑起来（训练 + 评测 + 出片），并额外跑一条 PPO 对照。

---

## 1. 为什么 6 GB 够

SuperMimic 的全部网络都是小 MLP：

| 组件 | 规模 |
|---|---|
| Dynamics（世界模型） | 输入 68+29+33=130 → 3×(2048) → 35，约 8.8 M 参数 |
| Actor（`MultiEncoderAE` + MLP） | 约 8.9 M |
| Critic | 0.24 M |

显存大头是三个**可以线性缩放**的项：

| 显存项 | 论文/默认配置 | 本机 6 GB 配置 | 实测/估计 |
|---|---|---|---|
| 动作库常驻 | BONES-SEED 264 h ≈ 6.7 GB | 单条 Webstser clip（41 KB） | ≈ 0 GB |
| MuJoCo Warp 并行仿真 | 4096 envs | **1024 envs** | ~1.0–1.5 GB |
| 想象 BPTT 激活 | `wm.batch 2048 × H 8`、`policy 4096 × H 16` | **`wm 4×1024 × H 8`、`policy 1024 × H 16`** | ~1.5–2 GB |
| replay buffer | 1000 步 | **500 步** | 小 |
| 模型 + 优化器 | 不变 | 不变 | ~0.2 GB |
| CUDA context + Xorg | — | 桌面占 300–500 MiB | ~0.5 GB |
| **训练峰值** | — | — | **3.6–3.9 GB / 6 GB** |

结论：**够用，余量约 2 GB**。省下来的关键不是"减模型"，而是"减 clip 数 + 减 BPTT 激活"。

---

## 2. 关键：`should_train` 这条隐式门槛

`supermimic_runner.py` 里每一步是否真的更新，取决于：

```
should_train = num_envs / wm.num_batches / wm.batch_size / wm.horizon * replay_ratio
```

按默认参数（`wm.num_batches=10, wm.batch_size=2048, wm.horizon=8, replay_ratio=16`）：

```
should_train = num_envs / 640
```

也就是说 **`num_envs < 640` 时一步都不训练**——训练日志里 WM/policy 时间是 `0.000s`，只有 collection 在跑，白烧 GPU。

我们用 512 环境跑了 60 轮才发现（reward 一直是 0.37），这就是为什么最终定 **1024 环境**。

---

## 3. 定版参数

### 3.1 SuperMimic

| 参数 | 默认 | 本机 | 理由 |
|---|---|---|---|
| `--num-envs` | 4096 | **1024** | 过 640 门槛，且 1024×默认 batch 会 OOM，见下 |
| `--runner.buffer-size` | 1000 | **500** | 单条 130 帧动作，500 步足够覆盖 |
| `--runner.wm.num-batches` | 10 | **4** | 显存 ×0.4 |
| `--runner.wm.batch-size` | 2048 | **1024** | 显存 ×0.5 |
| `--runner.policy.batch-size` | 4096 | **1024** | 显存 ×0.25 |
| `--runner.policy.horizon` | 16 | **16** | 不动（论文：有 critic 时 16 ≈ 无 critic 32） |
| `--runner.max-iterations` | 1 000 000 | **40000** | 2 h 55 m 预算 |
| `--runner.save-interval` | 1000 | **500** | 会覆盖，只留最新 |
| `--runner.log-interval` | 20 | **20** | 日志每 20 步 |

改之前 1024 envs + 默认 batch 直接 OOM：

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate ... 4.79 GiB is allocated by PyTorch
```

降下来之后稳定在 3.6–3.9 GB。

```bash
export UV_NO_SYNC=1
MUJOCO_GL=egl uv run python src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion-file ~/supermimic_ws/motions/webster.npz --num-envs 1024 \
  --runner.buffer-size 500 --runner.wm.num-batches 4 --runner.wm.batch-size 1024 \
  --runner.policy.batch-size 1024 --runner.policy.horizon 16 \
  --runner.max-iterations 40000 --runner.save-interval 500 --runner.log-interval 20 \
  --runner.run-name webster
```

### 3.2 PPO 基线

| 参数 | 值 |
|---|---|
| 任务 | `Mjlab-Tracking-Flat-Unitree-G1` + `sm_env_patch.py` |
| `--num-envs` | 1024 |
| `--max-iterations` | 25700（8 h 预算，实际 25500 被截止） |
| `--save-interval` | 500 |
| rollout | `num_steps_per_env 24`、`num_mini_batches 4`、`num_learning_epochs 5`、`lr 1e-3`（adaptive） |

显存占用 **2.0–2.3 GB**（PPO 只存 24 步 rollout ≈ 28 MB + 网络 84 MB + 仿真 1–1.5 GB）。

并发验证：训练 + 8 环境评测同时跑，`nvidia-smi` 总计 **2051 MiB / 6141 MiB**，安全 → 这是"边训边评测"的依据。

```bash
UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ~/supermimic_ws/motions/train_ppo_baseline.py \
  --num-envs 1024 --max-iterations 25700 --save-interval 500 --run-name ppo8h
```

---

## 4. 实测吞吐（这张卡上的真实数字）

| 任务 | 速度 | 2 h 55 m 能跑多少 |
|---|---|---|
| SuperMimic 训练 | **0.26 s/步**（WM 2.63 s + policy 1.83 s + collection 0.55 s 每 20 步） | 40000 步 |
| SuperMimic 评测 | 20 回合 × 16 环境 ≈ **45 s** | — |
| PPO 训练 | **1.0–1.2 s/迭代**（含 1024 环境 × 24 步采集 + 4 epoch 更新） | 约 9000 迭代 |
| 离屏渲染（720p + SSAA2） | 260 帧 ≈ **70 s**（≈ 0.27 s/帧） | — |
| 参考动作渲染 | 130 帧 ≈ **0.3 s**（413 帧/s） | — |

对比：论文 1×H100 上 3 h 到 0.90。这里是 **0.26 s/步 × 40000 步 = 2 h 55 m 到 0.83**，同量级——因为网络小、样本效率高，算力不是瓶颈，**显存才是**。

---

## 5. 坑清单（每条都实测过）

| # | 现象 | 根因 | 修法 |
|---|---|---|---|
| 1 | `wp.get_cuda_devices()` 返回 `[]`，`CUDA Toolkit 13.4, Driver 12.2 (insufficient)` | PyPI 的 warp 轮子用 CUDA 13.4 编译 | 驱动升到 **580+**（focal 源有 `nvidia-driver-580`），必须显式点名全部 `*-580` 包，否则 apt 报 `Holding Back nvidia-compute-utils-580` |
| 2 | `uv run` 后 torch 变 2.15.0（CUDA 13.2） | uv 自动按 lock 基础集同步 | `export UV_NO_SYNC=1` |
| 3 | supermimic `uv lock` 解析出 torch 2.15.0 | `[tool.uv.sources]` 只对直接依赖生效 | `dependencies` 里加 `"torch>=2.14.0"` + 显式 index |
| 4 | 1024 envs OOM（4.79 GiB） | 默认 `wm.batch 2048 × 10`、`policy 4096` | 按 §3.1 缩参数，或加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| 5 | 512 envs 训练但 reward 不涨、WM time 0.000 s | `should_train = num_envs/640` | 环境数 ≥ 640，用 1024 |
| 6 | 渲染 400 帧进程被杀（EXIT 137） | 全帧堆内存 ≈ 4.4 GB | 逐帧 `media.VideoWriter` 流式写 |
| 7 | `mediapy` 报 `Program 'ffmpeg' is not found` | mediapy 不走 `imageio-ffmpeg` | 把 venv 里的 `imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-*` 软链到 `~/.local/bin/ffmpeg` |
| 8 | `csv_to_npz --render` 不出视频 | 离线模式 `link_artifact` 抛 `NotImplementedError`，脚本提前退出 | 用 `scripts/render_motion.py` |
| 9 | `--render` 报 `Missing value for argument` | tyro 的 bool 需要显式值 | 写 `--render True` |
| 10 | 训练日志被 MuJoCo Warp 警告刷爆（23 MB 里 68 万行） | solver/linesearch overflow 警告 | `grep -v "solver iterations limit\|linesearch"` 过滤 |
| 11 | checkpoint 上传失败 `No API key configured` | 离线 wandb | 忽略，本地 `logs/` 已落盘 |
| 12 | 官方 `play.py` 跑不了 | 必填 `wandb_path` + `wandb.Api()` | 用 `scripts/play_local.py` |

---

## 6. 如果显存更小 / 想跑更大

**更小（4 GB）**：
`num-envs 768`（仍 > 640 门槛）、`wm.batch-size 512`、`policy.batch-size 512`、`policy.horizon 8`、关掉 `PYTORCH_CUDA_ALLOC_CONF` 之外的其它缓存；渲染单独跑，别与训练并发。

**更大（多 clip / BONES 子集）**：
动作库显存按 clip 数线性增长——130 帧/条 × 71 维 × 50 Hz 很小，100 条也才几十 MB，6 GB 完全能带；真正吃显存的是 `num_envs` 与 BPTT batch，这两项别同时放大。

**想更快**：
`num-envs` 到 1536（需要关掉桌面或降到 4 GB 占用）可以略微提吞吐；单卡上真正的加速来自减少每步的 WM/policy 更新次数（`replay_ratio`），但那会改变算法，不属于复现。

---

## 7. 一句话总结

**这张 6 GB 卡的限制不是"模型放不下"，而是"并行环境和 BPTT 激活放不下"。** 把 `num_envs` 定在 1024、把三个 batch 各缩一半，就能在 3.9 GB 内跑出 0.83 的最终分数——和论文 1×H100 的结果同量级。