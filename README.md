# SuperMimic × Unitree G1：在 6 GB 笔记本显卡上复现韦伯斯特前空翻

用**官方** [`HybridRobotics/supermimic`](https://github.com/HybridRobotics/supermimic)（commit `698ea39`，2026-11-18）代码，在**单张 RTX 4050 Laptop（6 GB）**上训练 Unitree G1 做出**韦伯斯特前空翻**（Webster front flip），并训练了一条 **PPO 基线**做对照。

参考动作来自公开的 G1 真动捕数据（`elijahgalahad/any4hdmi-g1-omni-extreme` 的 `hard_webster_flip_12`），不是手工摆的关键帧。

![SuperMimic vs PPO](media/ppo_vs_supermimic.png)

## 结论

| | SuperMimic | PPO-Sim |
|---|---|---|
| 墙钟时间 | **2 h 55 m** | **7 h 03 m**（最好点） |
| 归一化回报 | **0.8345 ± 0.0125** | **0.5802 ± 0.1398** |
| 失败率（早停率） | **0 %** | 5 % |
| 平均存活 | 129.0 / 130 帧 | 125.2 / 130 帧 |
| 真实环境步 | 41 M | 627 M |
| 每 GPU·小时得分 | **0.286** | **0.082** |

一样的动作、一样的奖励/终止/随机化、一样的 1024 环境、同一张卡：**PPO 多花 2.4 倍算力、15 倍样本，只拿到 SuperMimic 70% 的分数**。在 SuperMimic 训练完的 2.92 h 那个时刻，PPO 只有 0.335（失败率 35%）。

方向和论文 Fig. 4a 一致（论文：SuperMimic 1.2 h → 0.82；PPO-Sim 18 h 才 0.60–0.72，1/4/8 卡）。单动作是 PPO 最擅长的场景，所以差距远小于论文里"129,514 条动作"的全量基准，这符合预期。

### 差在哪（肉眼看不出来的部分）

![差距在哪里](media/where_the_gap_is.png)

六项奖励里，`body_linear_vel` 与 `body_angular_vel` 合计占 40% 权重，**视频里完全看不见**，而这两项恰好是 PPO 最弱的（58/57 % vs 81/82 %）。看得见的部分里，PPO 的问题是**向前超调 0.23 m、落地更深、躯干更歪**；平均根位置误差 0.442 m，SuperMimic 是 0.134 m。

## 视频

| 文件 | 内容 |
|---|---|
| [`media/three_way.mp4`](media/three_way.mp4) | 左 reference / 中 SuperMimic / 右 PPO，同一帧、0.5× 慢放 |
| [`media/side_by_side.mp4`](media/side_by_side.mp4) | 左 SuperMimic / 右 PPO，实时速度，带分数标签 |
| [`media/ppo_best_policy.mp4`](media/ppo_best_policy.mp4) | PPO 最好 checkpoint（iter 24000）推理，720p |
| [`media/sm_policy_parity.mp4`](media/sm_policy_parity.mp4) | SuperMimic 同参数重渲版 |

## 环境要求

| 项 | 要求 | 本仓库实测 |
|---|---|---|
| GPU | NVIDIA，Turing 或更新（sm_75+） | RTX 4050 Laptop，6 GB，sm_89 |
| 驱动 | **≥ 580**（PyPI 的 `warp-lang` 轮子用 CUDA 13.4 编译） | 580.126.09 |
| 系统 | Linux（Windows 未测） | Ubuntu 20.04，内核 5.15 |
| Python | 3.13（官方 `supermimic` 要求 `>=3.13,<3.14`） | 3.13.18 |
| torch | **2.14.1+cu126**（驱动 580 也兼容 cu126，没必要上 cu130） | 2.14.1+cu126 |
| 内存 | 建议 ≥ 16 GB | 15 GB |
| 磁盘 | 两个 venv 约 8 GB + 日志 | 已用 131 GB |

> 驱动 580 是硬门槛。535 会报 `CUDA Toolkit 13.4, Driver 12.2 (insufficient CUDA driver version!)`，`wp.get_cuda_devices()` 返回空列表。

## 快速开始

```bash
# 0) 两个仓库（官方代码 + 它的 mjlab fork）
mkdir -p ~/supermimic_ws && cd ~/supermimic_ws
git clone https://github.com/HybridRobotics/supermimic supermimic
git clone https://github.com/HybridRobotics/mjlab_research mjlab_research

# 1) mjlab 环境（cu126 分支，lock 里已经是 torch 2.14.1+cu126）
cd mjlab_research && uv sync --extra cu126
uv run python -c "import torch,warp as wp;wp.init();print(torch.__version__, wp.get_cuda_devices())"

# 2) supermimic 环境：必须把 torch 锁到 cu126，否则会装 CUDA 13.2 的 2.15.0
#    在 supermimic/pyproject.toml 的 dependencies 里加 "torch>=2.14.0"（关键！）
#    再加：
#    [tool.uv.sources]
#    torch = { index = "pytorch-cu126" }
#    [[tool.uv.index]]
#    name = "pytorch-cu126"
#    url = "https://download.pytorch.org/whl/cu126"
#    explicit = true
cd ../supermimic && uv lock && uv sync

# 3) 参考动作 → npz（50 Hz，务必显式传 --input-fps 50）
cd ../mjlab_research
MUJOCO_GL=egl WANDB_MODE=offline uv run python -m mjlab.scripts.csv_to_npz \
  --input-file ../supermimic-g1-webster/data/webster_real.csv \
  --input-fps 50 --output-name webster
cp /tmp/motion.npz ../supermimic-g1-webster/data/webster.npz

# 4) 训练（2 h 55 m，1024 环境）
cd ../supermimic
export UV_NO_SYNC=1     # 关键：否则 uv run 会把 torch 换回 2.15.0/CUDA13
MUJOCO_GL=egl uv run python src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion-file ~/supermimic-g1-webster/data/webster.npz --num-envs 1024 \
  --runner.buffer-size 500 --runner.wm.num-batches 4 --runner.wm.batch-size 1024 \
  --runner.policy.batch-size 1024 --runner.policy.horizon 16 \
  --runner.max-iterations 40000 --runner.save-interval 500 --runner.log-interval 20 \
  --runner.run-name webster

# 5) 评测（Appendix-F 口径）与出片
UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ../scripts/eval_compare.py --kind supermimic \
  --log-dir logs/SuperMimic-GenCoord-G1/<时间戳> --motion-file ../data/webster.npz \
  --episodes 20 --num-envs 16 --out /tmp/sm.json
UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ../scripts/play_local.py \
  --log-dir logs/SuperMimic-GenCoord-G1/<时间戳> --motion-file ../data/webster.npz \
  --out /tmp/policy.mp4 --steps 260 --sampling start --no-noise
```

## 仓库结构

```
data/     webster_real.csv（从公开 npz 截出的 mjlab CSV）、webster.npz（转换产物）
docs/     使用手册、规格转录、复现计划、评审记录、实验日志、6 GB 训练手记、代码导读、改机器人/改动作指南
media/    对比图、四格分析图、四个 mp4
scripts/  本次新增的全部脚本（评测、回放、出图、出片、PPO 基线、看门狗）
```

## 文档

| 文件 | 内容 |
|---|---|
| [docs/USAGE.md](docs/USAGE.md) | **使用手册**：环境准备、文件地图、六条工作流 A–F、脚本速查、以后再用 SuperMimic 的四条路径、故障速查 |
| [docs/PAPER_SPEC.md](docs/PAPER_SPEC.md) | 论文关键数值与本实现对应（维度、奖励、终止、评测口径） |
| [docs/REPRODUCTION_PLAN.md](docs/REPRODUCTION_PLAN.md) | 复现路线与本机裁剪方案（为什么用官方代码、6 GB 怎么放下） |
| [docs/REVIEW_LOG.md](docs/REVIEW_LOG.md) | 决策与踩坑台账（15 条，含证据与修法） |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | 实验日志：环境、数据、训练曲线、评测、PPO 对照 |
| [docs/RTX4050_6G_TRAINING.md](docs/RTX4050_6G_TRAINING.md) | 6 GB 显存训练手记：显存账、参数表、实测吞吐 |
| [docs/TRAINING_CODE.md](docs/TRAINING_CODE.md) | 训练用到的代码导读：上游文件 + 本仓库脚本，含参数表与调用链 |
| [docs/ADAPT_NEW_ROBOT_OR_MOTION.md](docs/ADAPT_NEW_ROBOT_OR_MOTION.md) | 换机器人 / 换动作要改哪里（逐项清单） |
| [docs/PPO_BASELINE.md](docs/PPO_BASELINE.md) | PPO 对照实验完整报告（含公平性对齐清单） |
| [docs/EXPLAINER.md](docs/EXPLAINER.md) | 用代码讲清楚 SuperMimic 到底在干什么（14 层，小白向） |
| [docs/TRAINING_LOG.md](docs/TRAINING_LOG.md) | 每次训练的参数卡（训练前备案） |

## 数据来源与许可

- 参考动作：`elijahgalahad/any4hdmi-g1-omni-extreme` → `motions/hard_webster_flip_12.npz`（HF 公开，源自 `Axellwppr/motion_tracking` 的 sim2real 集）。本仓库只放**截取并换轴后的 CSV/npz 衍生文件**，不放原始数据集。
- 代码：`HybridRobotics/supermimic`（Apache-2.0）、`HybridRobotics/mjlab_research`（Apache-2.0）。本仓库的 `scripts/` 为新增工具，同样以 Apache-2.0 发布。
- 论文：Liao et al., *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*, arXiv:2610.28480, CoRL 2026.

## 免责与已知局限

- 两个方法都只跑了**单种子**；PPO 在 24000→25500 之间从 0.580 掉到 0.531，自身方差就不小。
- PPO 侧只有 **1024 环境**（论文 PPO-Sim 用 8192）、单卡 6 GB，且 actor 观测 157 维（SuperMimic 的 actor 看 640 维目标 + 编码器），这些都会让 PPO 显得更差，报告里已声明。
- 训练在 25500 迭代被硬截止叫停（预算 25700），最后一个 checkpoint 完好。
- 未做真机部署、未做多动作基准、未做 H×critic 消融。