# 使用手册（USAGE）

这份文档回答两件事：**这个仓库里的东西怎么跑**、**以后想用 SuperMimic 做别的事该从哪下手**。
所有命令都可以直接复制；先设两个路径变量：

```bash
export WS=~/supermimic_ws                                  # 上游仓库所在的父目录
export REPO=$WS/supermimic-g1-webster                      # 本仓库
export SM=$WS/supermimic                                   # 官方 supermimic
export MJ=$WS/mjlab_research                               # 官方 mjlab fork
export UV_NO_SYNC=1                                        # 关键：否则 uv run 会把 torch 换回 CUDA13 版
```

---

## 0. 一分钟版

```bash
# 看训练好的策略（需要 $SM/logs/SuperMimic-GenCoord-G1/<时间戳>/ 里有 actor.pt + world_model.pt）
cd $SM && MUJOCO_GL=egl uv run python $REPO/scripts/play_local.py \
  --log-dir logs/SuperMimic-GenCoord-G1/2026-11-19_18-08-08 \
  --motion-file $REPO/data/webster.npz --out /tmp/webster.mp4 --steps 260 --sampling start --no-noise

# 网页实时看（浏览器打开 http://127.0.0.1:8080）
cd $SM && MUJOCO_GL=egl uv run python $REPO/scripts/play_viewer.py \
  --log-dir logs/SuperMimic-GenCoord-G1/2026-11-19_18-08-08 \
  --motion-file $REPO/data/webster.npz --sampling start --no-noise

# 评测（Appendix-F 口径，期望 0.83 ± 0.02）
cd $SM && MUJOCO_GL=egl uv run python $REPO/scripts/eval_compare.py --kind supermimic \
  --log-dir logs/SuperMimic-GenCoord-G1/2026-11-19_18-08-08 \
  --motion-file $REPO/data/webster.npz --episodes 20 --num-envs 16 --out /tmp/sm.json

# 从头训一个新的单动作（约 3 h）
cd $SM && MUJOCO_GL=egl uv run python src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion-file $REPO/data/webster.npz --num-envs 1024 \
  --runner.buffer-size 500 --runner.wm.num-batches 4 --runner.wm.batch-size 1024 \
  --runner.policy.batch-size 1024 --runner.policy.horizon 16 \
  --runner.max-iterations 40000 --runner.save-interval 500 --runner.log-interval 20 \
  --runner.run-name mywebster
```

---

## 1. 一次性环境准备（换机器才需要重做）

前提：NVIDIA 卡 ≥ 6 GB、**驱动 ≥ 580**、Python 3.13（uv 自动装）、磁盘 ≥ 12 GB。

```bash
# 1.1 驱动（Ubuntu 20.04 示例；必须显式点名全部 580 包，否则 apt 报 Holding Back）
sudo apt-get update
sudo apt-get install -y nvidia-driver-580 nvidia-compute-utils-580 nvidia-utils-580 \
  libnvidia-gl-580 xserver-xorg-video-nvidia-580 libnvidia-cfg1-580 \
  nvidia-dkms-580 nvidia-kernel-common-580 linux-headers-$(uname -r)
sudo reboot
nvidia-smi      # 期望 Driver Version: 580.x

# 1.2 两个上游仓库
mkdir -p $WS && cd $WS
git clone https://github.com/HybridRobotics/supermimic
git clone https://github.com/HybridRobotics/mjlab_research

# 1.3 mjlab（lock 里已经是 torch 2.14.1+cu126）
cd $MJ && uv sync --extra cu126

# 1.4 supermimic：必须改 pyproject 把 torch 钉在 cu126（否则装 CUDA 13.2 的 2.15.0）
#     在 dependencies 里加 "torch>=2.14.0"，并追加：
#       [tool.uv.sources]
#       torch = { index = "pytorch-cu126" }
#       [[tool.uv.index]]
#       name = "pytorch-cu126"
#       url = "https://download.pytorch.org/whl/cu126"
#       explicit = true
cd $SM && uv lock && uv sync

# 1.5 三条验收
cd $MJ && uv run python -c "import torch,warp as wp;wp.init();print(torch.__version__, torch.version.cuda, wp.get_cuda_devices())"
# 期望：2.14.1 12.6 ['cuda:0']
cd $SM && uv run python -c "import supermimic, warp; print('ok')"
```

> 如果 `wp.get_cuda_devices()` 返回 `[]`，看 `docs/REVIEW_LOG.md` 的 P1/P2。

---

## 2. 仓库文件地图

| 路径 | 是什么 | 什么时候用 |
|---|---|---|
| `README.md` | 总览、结论、快速开始 | 第一次看 |
| `docs/USAGE.md` | 本文件 | 日常操作 |
| `docs/PAPER_SPEC.md` | 论文数值 ↔ 代码行号 | 想核对"论文到底怎么定义的" |
| `docs/REPRODUCTION_PLAN.md` | 复现计划、里程碑、预算 | 想按顺序重做一遍 |
| `docs/REVIEW_LOG.md` | 10 条决策 + 18 条踩坑 | 报错时先查这里 |
| `docs/EXPERIMENTS.md` | 实验日志（时间顺序） | 想知道每个数字怎么来的 |
| `docs/RTX4050_6G_TRAINING.md` | 6 GB 显存账与参数 | 换卡 / 调 batch |
| `docs/TRAINING_CODE.md` | 训练代码导读 + 参数表 | 想改代码前 |
| `docs/ADAPT_NEW_ROBOT_OR_MOTION.md` | 换机器人/换动作清单 | 换 H1、换动作 |
| `docs/PPO_BASELINE.md` | PPO 对照完整报告 | 引用结论 |
| `docs/EXPLAINER.md` | 14 层原理讲解 | 讲给别人听 |
| `docs/TRAINING_LOG.md` | 每次训练的参数卡 | 复现某次 run |
| `data/webster_real.csv` | 130 帧 @50 Hz 的参考动作（mjlab CSV） | 重新转 npz |
| `data/webster.npz` | 转换后的 50 Hz npz（训练直接用它） | 训练/评测 |
| `data/handmade_webster.csv` | 手搓关键帧版本（仅对照，物理不真） | 不需要 |
| `media/*.mp4` | 四个成品视频 | 展示 |
| `media/*.png/pdf/csv/json` | 曲线、四格分析、原始评测数据 | 写报告 |
| `scripts/play_local.py` | 本地权重 → mp4 | 出片 |
| `scripts/play_viewer.py` | viser 网页实时播放 | 交互观察 |
| `scripts/play_ppo.py` | PPO 权重 → mp4 | 对照出片 |
| `scripts/render_motion.py` | 只播参考动作 | 做 reference 视频 |
| `scripts/eval_compare.py` | Appendix-F 评测（SM 或 PPO） | 要一个分数 |
| `scripts/eval_sweep.py` | 扫一个 run 的所有 checkpoint | 画学习曲线 |
| `scripts/trace_root.py` | 记录根部轨迹 | 做轨迹图 |
| `scripts/make_curve.py` | SM 横线 + PPO 曲线 | 出对比图 |
| `scripts/make_terms_fig.py` | 逐项奖励 + 轨迹四格图 | 解释"差在哪" |
| `scripts/compose_sbs.py` / `compose_grid.py` | 视频拼接/慢放 | 出对比视频 |
| `scripts/sm_env_patch.py` | 把 mjlab 的 PPO 环境对齐成 SM 的 | 跑 PPO 前必须 |
| `scripts/train_ppo_baseline.py` | 跑 PPO | 对照 |
| `scripts/watch_ppo.py` | 定时评测 + 达标自动停 + 硬截止 | 无人值守训练 |
| `scripts/post_train.sh` | 训练结束后自动出全套产物 | 长时间训练 |
| `scripts/start_watch.sh` | 后台启动看门狗 | 同上 |
| `scripts/snapshot_ckpts.sh` | 按 mtime 备份权重 | 上游覆盖式保存的补丁 |

---

## 3. 六条常用工作流

### 工作流 A：我有一段新动作，想训练

```bash
# A1. 准备 CSV（36 列：pos(m) 3 + quat xyzw 4 + 关节角 rad N；G1 是 N=29）
#     源数据若是 qpos(T,36) 且四元数是 wxyz，先换轴：
python3 - <<'PY'
import numpy as np
q = np.load("raw.npz")["qpos"]                    # (T,36) 50 fps, quat=wxyz
seg = q[250:380].copy()                           # 例：截 5.0–7.6 s
seg[:, :3] -= seg[0, :3]                          # 平移回原点
out = np.concatenate([seg[:, :3], seg[:, [4,5,6,3]], seg[:, 7:]], axis=1)
np.savetxt("newmotion.csv", out, delimiter=",", fmt="%.6f")
PY

# A2. 转 npz（--input-fps 必须与源数据一致！）
cd $MJ && MUJOCO_GL=egl WANDB_MODE=offline uv run python -m mjlab.scripts.csv_to_npz \
  --input-file ~/newmotion.csv --input-fps 50 --output-name newmotion
cp /tmp/motion.npz ~/newmotion.npz

# A3. 先渲参考动作确认姿态（1 秒）
cd $SM && MUJOCO_GL=egl uv run python $REPO/scripts/render_motion.py ~/newmotion.npz \
  --out /tmp/ref.mp4 --width 1280 --height 720 --distance 2.5

# A4. 冒烟（4 迭代，1 分钟）看维度和显存
MUJOCO_GL=egl uv run python src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion-file ~/newmotion.npz --num-envs 32 --runner.max-iterations 4 \
  --runner.wm.num-batches 1 --runner.wm.batch-size 64 --runner.run-name smoke

# A5. 正式训练
MUJOCO_GL=egl uv run python src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion-file ~/newmotion.npz --num-envs 1024 \
  --runner.buffer-size 500 --runner.wm.num-batches 4 --runner.wm.batch-size 1024 \
  --runner.policy.batch-size 1024 --runner.policy.horizon 16 \
  --runner.max-iterations 40000 --runner.save-interval 500 --runner.log-interval 20 \
  --runner.run-name newmotion
```

**参数怎么估**：`max-iterations ≈ clip 帧数 × 300`；`buffer-size ≥ clip 帧数 × 2`。clip 越长，两者都要放大。

### 工作流 B：训练时看进度 / 停下来

```bash
# 进度（一行）
grep "Learning iteration" logs/SuperMimic-GenCoord-G1/<ts>/train.log | tail -1

# 过滤 MuJoCo 的 solver 刷屏
tail -f logs/SuperMimic-GenCoord-G1/<ts>/train.log | grep -v "solver iterations limit\|linesearch"

# 正常结束 = 跑满 max_iterations；要提前停就 Ctrl+C（checkpoint 每 save-interval 覆盖一次）
```

看什么：`error_anchor_rot` 从 1.0 附近掉到 0.04 rad 才算"真翻过去了"（站着不动是 3.14）。

### 工作流 C：评测一个 checkpoint

```bash
# SuperMimic（权重目录里要有 world_model.pt 与 actor.pt）
cd $SM && MUJOCO_GL=egl uv run python $REPO/scripts/eval_compare.py --kind supermimic \
  --log-dir logs/SuperMimic-GenCoord-G1/<ts> --motion-file $REPO/data/webster.npz \
  --episodes 20 --num-envs 16 --out /tmp/sm.json

# 加 --per-term 会给出每项奖励占上限的比例（解释"为什么分数不高"）
... --per-term --out /tmp/sm_terms.json

# PPO
cd $MJ && MUJOCO_GL=egl uv run python $REPO/scripts/eval_compare.py --kind ppo \
  --ckpt $WS/logs_ppo/g1_tracking/<run>/model_24000.pt --motion-file $REPO/data/webster.npz \
  --episodes 20 --num-envs 16 --actor-hidden 2048 1024 512 256 --critic-hidden 256 128 \
  --out /tmp/ppo.json
```

口径：`normalized_return = Σreward / (clip_len × 5.0 × 0.02)`，G1 Webster 的 clip 是 130 帧 → 分母 **13.0**。

### 工作流 D：出视频

```bash
# D1 策略视频（720p，2× 抗锯齿，qp16）
cd $SM && MUJOCO_GL=egl uv run python $REPO/scripts/play_local.py \
  --log-dir logs/SuperMimic-GenCoord-G1/<ts> --motion-file $REPO/data/webster.npz \
  --out /tmp/sm.mp4 --steps 260 --sampling start --no-noise

# D2 慢放 / 循环更久
... --steps 400 --fps 25        # 400 步 @25fps = 16 s，2 倍慢动作

# D3 参考动作视频（做对比用，分辨率必须与 D1 一致）
cd $SM && MUJOCO_GL=egl uv run python $REPO/scripts/render_motion.py $REPO/data/webster.npz \
  --out /tmp/ref.mp4 --width 1280 --height 720 --distance 2.5

# D4 两路并排（带分数标签）
cd $MJ && uv run python $REPO/scripts/compose_sbs.py \
  --left /tmp/sm.mp4 --left-label "SuperMimic" --left-score 0.834 \
  --right /tmp/ppo.mp4 --right-label "PPO-Sim" --right-score 0.580 --out /tmp/sbs.mp4
```

### 工作流 E：加一条 PPO 对照

```bash
# E1 先跑 60 迭代标定成本（90 秒）
cd $MJ && MUJOCO_GL=egl uv run python $REPO/scripts/train_ppo_baseline.py \
  --motion-file $REPO/data/webster.npz --num-envs 1024 --max-iterations 60 \
  --save-interval 20 --run-name calib

# E2 正式（8 h ≈ 25700 迭代 @1.1 s/迭代）
MUJOCO_GL=egl uv run python $REPO/scripts/train_ppo_baseline.py \
  --motion-file $REPO/data/webster.npz --num-envs 1024 --max-iterations 25700 \
  --save-interval 500 --run-name ppo8h

# E3 无人值守：每 30 min 评测，达标（≥0.815 且失败率 ≤5%，连续 2 次）或到 21:40 自动停
bash $REPO/scripts/start_watch.sh --run-dir $WS/logs_ppo/g1_tracking/<run> \
  --motion-file $REPO/data/webster.npz --interval 1800 --min-return 0.815 --max-fail 0.05 \
  --patience 2 --hard-stop-at 21:40

# E4 训练结束自动出全套产物
nohup bash $REPO/scripts/post_train.sh > /tmp/post_train.log 2>&1 &
```

### 工作流 F：接到别的仿真器 / 真机

策略的输入输出是固定的：

| 项 | 维度 | 内容 |
|---|---|---|
| actor 观测 | 93 × 10 帧 | 关节位置相对默认姿态 29 + 关节速度 29 + 基座角速度 3 + 投影重力 3 + 上一动作 29 |
| actor 目标 | 640 | 未来 10 帧的 (关节位置 29 + 关节速度 29) + 相对位置 30 + 相对朝向 60（去掉与当前帧重合的 3 维） |
| 动作 | 29 | 归一化关节设定点；`q_sp = 0.25 × effort/stiffness × a + q⁰` |

也就是说：**你必须自己算 goal**（从参考动作取未来 10 帧），这是动作模仿策略和普通 RL 策略最大的区别——没有 goal 它不知道该模仿什么。

`docs/ADAPT_NEW_ROBOT_OR_MOTION.md` 里有完整的接入清单。注意本仓库**没有**实现 `deploy_mimic.py`（在 `~/unitree_rl_gym/deploy` 里用 MuJoCo 跑 29-DoF G1 的那条路），要做得按那份文档手写：读 `d.qpos/qvel` → 拼 93 维 → 从 npz 取未来 10 帧算 640 维 goal → actor → PD 力矩。

---

## 4. 脚本速查

| 脚本 | 必需参数 | 关键可选参数 | 在哪跑 |
|---|---|---|---|
| `play_local.py` | `--log-dir --motion-file` | `--steps --sampling --no-noise --height --width --ssaa --fps --qp --distance` | `$SM` |
| `play_viewer.py` | `--log-dir --motion-file` | `--port`（无效，固定 8080）`--viewer` | `$SM` |
| `play_ppo.py` | `--ckpt --motion-file` | 同上 + `--actor-hidden --critic-hidden` | `$MJ` |
| `render_motion.py` | 位置参数 `<npz>` | `--out --width --height --distance --elevation --azimuth` | `$SM` |
| `eval_compare.py` | `--kind --motion-file --out` | `--log-dir`（sm）/`--ckpt`（ppo）`--episodes --num-envs --per-term` | `$SM` / `$MJ` |
| `eval_sweep.py` | `--run-dir --motion-file --out` | `--stride --episodes --num-envs` | `$MJ` |
| `trace_root.py` | `--kind --motion-file --out` | `--log-dir`/`--ckpt` `--steps --episodes` | `$SM` / `$MJ` |
| `make_curve.py` | `--ppo-curve --sm-eval --out` | — | `$MJ` |
| `make_terms_fig.py` | `--sm-terms --ppo-terms --sm-trace --ppo-trace --out` | — | `$MJ` |
| `compose_sbs.py` | `--left --right --out` | `--left/right-label --left/right-score --qp` | `$MJ` |
| `compose_grid.py` | `--video --out` | `--qp --fps --stretch` | `$MJ` |
| `train_ppo_baseline.py` | `--motion-file` | `--num-envs --max-iterations --save-interval --run-name --log-root` | `$MJ` |
| `watch_ppo.py` | `--run-dir --motion-file` | `--interval --min-return --max-fail --patience --hard-stop-at --flag` | `$MJ` |

---

## 5. 以后再用 SuperMimic：四条路径

### 路径 1：只想看/演示已有策略（0 成本）

→ 工作流 C + D。权重在 `$SM/logs/SuperMimic-GenCoord-G1/<ts>/` 里（`actor.pt` 38 MB、`world_model.pt` 34 MB、`critic.pt` 0.9 MB）。把这两个文件拷到任何机器，只要有同样的环境就能跑。

### 路径 2：训练更多单动作（3 h/个，6 GB 卡可行）

→ 工作流 A。**关键是参考动作**：必须是 G1 重定向过、50 Hz、关节顺序与 mjlab 一致的 npz。公开可用的来源：

| 来源 | 内容 | 备注 |
|---|---|---|
| `elijahgalahad/any4hdmi-g1-omni-extreme` | 14 条极端动作（前空翻、侧空翻、后空翻、跑跳） | 本仓库用的就是这个 |
| `elijahgalahad/any4hdmi-g1-extreme-demo` | BONES 的 `flip_360_hero_landing` 等 | 后空翻 + 英雄落地 |
| `lvhaidong/LAFAN1_Retargeting_Dataset` | LAFAN1 40 条（走跑跳） | 冒烟/基线首选 |
| `openhe/g1-retargeted-motions` | 174 条日常动作 | 23-DoF，需要处理 |
| `bones-studio/seed` | 129,514 条（gated，23.5 GB） | 论文全量基准才需要 |

自己拍视频重定向（GMR / mink）成本高，一般不值得。

### 路径 3：一次训多个动作（论文的做法）

把 `--motion-file` 换成 glob（`'$WS/motions/*.npz'`），`buffer-size` 放大到几千，`max-iterations` 相应放大。多动作时重置采样会在 clip 之间分布，这正是论文能用一个策略覆盖 129k 条动作的机制。6 GB 卡能带几十条，上百条会吃紧（动作库常驻显存按 clip 数线性涨，但压缩后每条约 0.2 MB，其实还好；真正的瓶颈仍是 env 数与 BPTT batch）。

### 路径 4：复现论文全量基准（需要多卡 + BONES-SEED）

单卡 6 GB 做不到。要么申请 `bones-studio/seed` 用 4×A100/H100 跑官方代码（`num-envs 4096`），要么直接参考第三方复现（`gitee.com/flybyf/supermimic-win-8g-vram`、`CuboiLeo/SuperMimic-Reproduced`），它们已经把数据管线、过滤、多卡 all-reduce 都做完了。

---

## 6. 常见故障速查

| 现象 | 原因 | 修法 | 详见 |
|---|---|---|---|
| `insufficient CUDA driver version` | 驱动 < 580 | 升驱动 | REVIEW_LOG P1 |
| `apt` 报 `Holding Back nvidia-compute-utils-580` | 缺显式包名 | 显式点名全部 `*-580` | P2 |
| `uv run` 后 torch 变 2.15.0 | 自动同步 | `export UV_NO_SYNC=1` | P3 |
| `uv lock` 解析出 2.15.0 | 缺直接依赖 | `dependencies` 加 `torch>=2.14.0` | P4 |
| OOM 4.79 GiB | batch 太大 | 缩 `wm.num-batches/wm.batch-size/policy.batch-size` | P5 |
| 训练 reward 不涨、WM 时间 0.000 s | `num_envs < 640` | 用 1024 | RTX4050 §2 |
| `Program 'ffmpeg' is not found` | mediapy 不用 imageio-ffmpeg | 软链 ffmpeg 到 `~/.local/bin` | P7 |
| 渲染长视频被 kill（137） | 帧全攒内存 | 用流式 writer（脚本已改） | P8 |
| `csv_to_npz --render` 无视频 | 离线 `link_artifact` 抛错 | 用 `render_motion.py` | P6 |
| `--render` 报缺少参数 | tyro bool | 写 `--render True` | P6 |
| 官方 `play.py` 起不来 | 必填 `wandb_path` | 用 `play_local.py` | P9 |
| 有时能翻有时不能 | `sampling=external` 随机相位 | 演示用 `--sampling start` | P10 |
| `runner sampling_mode ... needs external` | runner/env 模式不一致 | 脚本已同时设置 | P11 |
| 分数只有 0.0x | 分母漏乘 `dt` | `clip×5×0.02` | P12 |
| PPO 加载 `size mismatch 2048 vs 512` | 网络规模没传 | `--actor-hidden 2048 1024 512 256 --critic-hidden 256 128` | P14 |
| 日志被 solver 警告刷爆 | MuJoCo Warp | `grep -v "solver iterations limit"` | P16 |

---

## 7. 维护与清理

```bash
# 一次训练占多少
du -sh $SM/logs/SuperMimic-GenCoord-G1/<ts>        # 约 75 MB（两个权重）
du -sh $WS/logs_ppo/g1_tracking/<run>              # 每个 checkpoint 37 MB × 50 个 ≈ 1.9 GB
du -sh $SM/.venv $MJ/.venv                         # 各 7–8 GB

# 只保留最近 3 个 checkpoint
cd $WS/logs_ppo/g1_tracking/<run> && ls -t model_*.pt | tail -n +4 | xargs -r rm

# 重新从 CSV 生成 npz（幂等）
cd $MJ && MUJOCO_GL=egl WANDB_MODE=offline uv run python -m mjlab.scripts.csv_to_npz \
  --input-file $REPO/data/webster_real.csv --input-fps 50 --output-name webster
```

---

## 8. 一句话决策树

- **只想看效果** → 工作流 D1。
- **想换个动作** → 工作流 A（3 h）。
- **想对比算法** → 工作流 C + E（8 h）。
- **想接自己的仿真/真机** → `docs/ADAPT_NEW_ROBOT_OR_MOTION.md`（注意 goal 要自己算）。
- **想复现论文全量** → 换多卡 + BONES-SEED，本仓库不覆盖。