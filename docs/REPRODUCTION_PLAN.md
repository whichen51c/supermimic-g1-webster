# 复现计划（REPRODUCTION_PLAN）

**状态：v1.0，2026-11-19 定稿并按此实施；2026-11-26 追加 PPO 对照。** 实施中偏离计划的决定与实测数据记录在 [`EXPERIMENTS.md`](EXPERIMENTS.md)，本文件不回改。

---

## 0. 一页总览

**目标**：让 Unitree G1 在物理仿真里做出**韦伯斯特前空翻**，并且用**官方代码**跑通 SuperMimic 的完整训练—评测—回放链路；额外加一条 PPO 基线做对照。

**路线选择**

| 方案 | 否决/采用理由 |
|---|---|
| 第三方复现（`CuboiLeo/SuperMimic-Reproduced`、`Shimingyi/allmimic`、`jyl681/blinkmimic2`） | 有现成 checkpoint 但都是 BONES-SEED 全量训练的多动作策略，**不含 Webster**；而且"用别人的权重"不算复现 |
| 申请 BONES-SEED（23.5 GB gated） | 时间成本高，且它也没有 Webster，只有 `flip_360`（原地前空翻/后空翻） |
| 自己重定向 AMASS | 17,714 个 clip 里没有 flip 类动作，人工重定向 Webster 需要 SMPL 视频 + GMR，链路长 |
| **官方代码 + 开源真动捕 clip** | ✅ 官方代码是唯一"复现"的定义；`any4hdmi-g1-omni-extreme` 的 `hard_webster_flip_12` 是**真动捕 + 已重定向到 G1 29-DoF**，格式与 mjlab 完全兼容 |
| PPO 对照 | 论文唯一的 controlled comparison，能在单卡上复现方向性结论 |

**里程碑与验收**

| 里程碑 | 内容 | 验收标准 | 实际 |
|---|---|---|---|
| M0 | 环境就绪 | `wp.get_cuda_devices()` 非空、torch 可用、`list-envs` 能列出 tracking 任务 | ✅ 驱动升 580 后通过 |
| M1 | 参考动作 | CSV → npz，130 帧 @50 Hz，关节角在 `g1.xml` 限位内，可视化确认"起手站立—中途倒置—落地站起" | ✅ `webster.npz`（41 KB） |
| M2 | 训练跑通 | 冒烟 4 迭代 exit 0，维度打印 71/670/33/68/35 | ✅ 2026-11-19 |
| M3 | 训练收敛 | Appendix-F 口径 normalized return ≥ 0.80，失败率 ≤ 5 % | ✅ **0.8345，失败 0 %** |
| M4 | 回放 | 离线脚本能出 720p 视频，画面确认完整 360°（含倒置帧） | ✅ `play_local.py` |
| M5 | PPO 对照 | 同动作/奖励/终止/DR/网络规模/1024 环境，跑 ≥ 7 h，出学习曲线 | ✅ 7 h 03 m → 0.5802 |
| M6 | 交付 | 曲线图 + CSV + 两种视频 + 报告 | ✅ |

---

## 1. 范围与不做的事

**做**：单动作（Webster）的端到端复现；6 GB 显存裁剪；离线评测/回放；PPO 对照曲线。

**不做**：BONES-SEED 全量基准（无数据、无算力）；多动作策略；真机部署；H×critic 消融；ONNX 导出；速度接口。

---

## 2. 环境（已实测）

| 项 | 值 |
|---|---|
| 系统 | Ubuntu 20.04.6，内核 5.15.0-67（升级驱动后 grub 首项是 5.15.0-139） |
| CPU / 内存 | i5-13500HX（14C/20T）/ 15 GB |
| GPU | RTX 4050 Laptop，6141 MiB，sm_89 |
| 驱动 | 535.230.02 → **580.126.09**（focal 源，DKMS） |
| CUDA toolkit | 不装（wheel 自带 runtime） |
| Python | 3.13.18（uv 管理） |
| torch | **2.14.1+cu126** |
| warp-lang / mujoco-warp | 1.18.0 / 4.0.1（mjlab_research lock） |
| mjlab | 1.6.0（editable，`mjlab_research` fork commit `6ea3e57`） |
| supermimic | commit `698ea39`（2026-11-18） |

### 2.1 安装步骤

```bash
mkdir -p ~/supermimic_ws && cd ~/supermimic_ws
git clone https://github.com/HybridRobotics/supermimic supermimic
git clone https://github.com/HybridRobotics/mjlab_research mjlab_research

# (1) mjlab：cu126 分支，lock 里已是 torch 2.14.1+cu126，无需改文件
cd mjlab_research && uv sync --extra cu126

# (2) supermimic：必须显式改 pyproject（见 REVIEW_LOG P3）
cd ../supermimic && uv lock && uv sync

# (3) 每次运行前
export UV_NO_SYNC=1
```

### 2.2 验收

```bash
uv run python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 期望 2.14.1+cu126 12.6 True NVIDIA GeForce RTX 4050 Laptop GPU
uv run python -c "import warp as wp;wp.init();print(wp.get_cuda_devices())"
# 期望 ['cuda:0']
uv run list-envs | grep -i tracking
# 期望 Mjlab-Tracking-*
```

---

## 3. 数据流（对应论文 Fig. 2）

```
真动捕 npz (qpos T×36, 50 Hz)
   │  截取 5.0–7.6 s；平移回原点；quat wxyz→xyzw
   ▼
webster_real.csv  (130 行 × 36 列：pos 3 + quat 4 + 关节 29)
   │  mjlab csv_to_npz --input-fps 50（重采样 + 差分速度）
   ▼
webster.npz  (fps/joint_names/joint_pos/joint_vel/root_pos_w/root_quat_w/root_lin_vel_w/root_ang_vel_w)
   │  MotionLoader：每帧 71 维状态
   ▼
Sim ──► replay buffer (500 步) ──► 世界模型训练（k=8 自回归）
   │                                   │
   └─► 真实 reward（8 项）              ▼
                    想象 rollout（H=16 BPTT）──► actor 梯度
```

---

## 4. 关键设计决策

| # | 决策 | 理由 | 结果 |
|---|---|---|---|
| D1 | 用官方代码而不是第三方复现 | "复现"要求代码同源；第三方仓库多为全量多动作，且无 Webster | 官方代码 5922 行，可读性尚可 |
| D2 | 参考动选用开源真动捕 | 手搓关键帧物理不真；UniStore 包需登录且结构未知 | 动作形态与视频一致 |
| D3 | 6 GB 不改算法，只改 batch/env 数 | 论文的网络很小，瓶颈在并行仿真与 BPTT 激活 | 3.9 GB 峰值，0.83 |
| D4 | `num_envs = 1024` | `should_train = num_envs/640` 的硬门槛 | 512 环境等于白跑 |
| D5 | 离线评测口径用 Appendix F | 与论文可比 | 0.8345 vs 论文 0.82 |
| D6 | PPO 侧写 `sm_env_patch.py` 统一对齐 | 5 处配置差异，散落修改易漏 | 对齐后可比的 0.5802 |
| D7 | 用墙钟对齐而不是迭代数 | 两者"迭代"含义不同（1024×20 ms vs 1024×24 步） | 2.92 h 时刻 PPO=0.335 |
| D8 | 不重跑 SuperMimic 拿曲线 | checkpoint 每 500 步覆盖，没有历史 | 用终点横线 + PPO 学习曲线 |
| D9 | 训练前报参数、不擅自启停 | 用户明确要求 | `docs/TRAINING_LOG.md` 记录 |
| D10 | 硬截止 21:40 | 用户要求"十点前结束" | 停 25500，权重完好 |

---

## 5. 仓库结构

```
README.md                 总览、结论、快速开始
docs/
  PAPER_SPEC.md           论文数值 + 代码对应
  REPRODUCTION_PLAN.md    本文件
  REVIEW_LOG.md           决策与踩坑台账
  EXPERIMENTS.md          实验日志
  RTX4050_6G_TRAINING.md  6 GB 训练手记
  TRAINING_CODE.md        训练代码导读
  ADAPT_NEW_ROBOT_OR_MOTION.md  换机器人/换动作清单
  PPO_BASELINE.md         PPO 对照完整报告
  EXPLAINER.md            小白向原理讲解
  TRAINING_LOG.md         每次训练的参数卡
data/                     webster_real.csv / webster.npz / handmade_webster.csv
media/                    图、csv、json、4 个 mp4
scripts/                  评测、回放、出图、出片、PPO 基线、看门狗
```

---

## 6. 分阶段实施（回放版）

| 阶段 | 内容 | 耗时 |
|---|---|---|
| P0 | 驱动 580 + 两个 venv | 约 40 min（含 16 min 下载 134 个包） |
| P1 | 数据：找动作、截取、转换、可视化确认 | 半天（找动作是大头） |
| P2 | 冒烟训练（4 迭代）验维度与显存 | 5 min |
| P3 | 正式训练 40000 步 | **2 h 55 m** |
| P4 | 评测 + 回放 + 出片 | 30 min |
| P5 | PPO 对照 | **7 h 35 m** |

---

## 7. 计算预算

| 项 | 值 |
|---|---|
| SuperMimic 训练 | 2.92 GPU·h |
| PPO 训练 | 7.5 GPU·h |
| 评测（14 checkpoint × 20 回合） | 约 15 min |
| 渲染 | 约 5 min |
| **合计** | **约 11 GPU·h**，一张 6 GB 笔记本卡 |

---

## 8. 风险登记

| 风险 | 影响 | 现状/对策 |
|---|---|---|
| 驱动升不上 580 | warp 完全不可用 | 已解决（apt 显式点名全部 580 包） |
| 找不到开源 Webster | 只能手搓，物理不真 | 已解决（`omni-extreme`） |
| 6 GB 放不下 | 只能降到 512 环境 → 不训练 | 已解决（1024 + 缩 batch） |
| 单条 clip 过拟合/学不会 | 无结果 | 未发生（0.83） |
| 官方 `play.py` 依赖 wandb | 无法回放 | 已解决（自写 3 个离线脚本） |
| PPO 在 6 GB 上跑不完 | 对照缺失 | 已用硬截止 + 每 500 步存档兜住 |

---

## 9. 前置条件

- 一张 ≥ 6 GB 的 NVIDIA 卡 + 驱动 ≥ 580；
- 能访问 HuggingFace（拿参考动作）和 PyTorch cu126 索引；
- 约 10 GB 磁盘、12 GPU·h 预算。

---

## 附录 A：命令速查

```bash
# 训练
cd ~/supermimic_ws/supermimic && UV_NO_SYNC=1 MUJOCO_GL=egl uv run python \
  src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 --motion-file ../data/webster.npz \
  --num-envs 1024 --runner.buffer-size 500 --runner.wm.num-batches 4 \
  --runner.wm.batch-size 1024 --runner.policy.batch-size 1024 --runner.policy.horizon 16 \
  --runner.max-iterations 40000 --runner.save-interval 500 --runner.log-interval 20 --runner.run-name webster

# 评测（SM）
UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ../scripts/eval_compare.py --kind supermimic \
  --log-dir logs/SuperMimic-GenCoord-G1/<ts> --motion-file ../data/webster.npz --episodes 20 --num-envs 16 --out /tmp/sm.json

# 评测（PPO）
cd ../mjlab_research && UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ../scripts/eval_compare.py --kind ppo \
  --ckpt <model.pt> --motion-file ../data/webster.npz --episodes 20 --num-envs 16 --out /tmp/ppo.json

# 出片 / 出图
UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ../scripts/play_local.py --log-dir <ts> --motion-file ../data/webster.npz --out /tmp/sm.mp4 --steps 260 --sampling start --no-noise
UV_NO_SYNC=1 uv run python ../scripts/make_curve.py --ppo-curve ../media/ppo_curve.json --sm-eval ../media/sm_eval.json --out ../media/ppo_vs_supermimic.png
```

## 附录 B：估算依据

- 训练速度 0.26 s/步来自实测（WM 2.63 s + policy 1.83 s + collection 0.55 s / 20 步）；
- 显存 3.6–3.9 GB 来自训练期间 `nvidia-smi` 采样；
- PPO 1.0–1.2 s/迭代来自 25500 迭代 / 7.5 h；
- 评测 45 s/20 回合来自实测。