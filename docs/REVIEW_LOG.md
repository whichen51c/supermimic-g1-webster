# 决策与踩坑台账（REVIEW_LOG）

两条线：**D** = 设计与实现决定；**P** = 实测踩到的坑（都给了证据与修法）。
按"发现时间"排序，不按重要性。

---

## 一、决策（D）

### D1 用官方代码，不做第三方复现

第三方 `CuboiLeo/SuperMimic-Reproduced`、`Shimingyi/allmimic`、`jyl681/blinkmimic2` 都有权重，但都是 BONES-SEED 全量训练的多动作策略，**没有 Webster**；用别人的权重也不叫复现。
→ 采用 `HybridRobotics/supermimic@698ea39` + `HybridRobotics/mjlab_research@6ea3e57`。

### D2 参考动选用开源真动捕，不用 UniStore 的动作包

UniStore 的 `G1-韦伯斯特前空翻`（`u_art_000185`，第三方"偕作科技"，免费）需要登录领取，包内是否含参考动作未知；而 `elijahgalahad/any4hdmi-g1-omni-extreme` 的 `hard_webster_flip_12.npz` 是公开的仿真级 qpos，**格式直接兼容**。
→ 代价：动捕演员的落地是"坐地缓冲"，不是干净的双脚落地；这是数据本身，不是转换错误。

### D3 6 GB 卡上不改算法，只缩 batch / env 数

理由：网络总参数约 18 M，显存大头是并行仿真与 BPTT 激活。
→ 结果：`num_envs 1024`、`wm 4×1024`、`policy 1024×H16`、`buffer 500`，峰值 **3.6–3.9 GB**。

### D4 `num_envs` 必须 ≥ 640

`should_train = num_envs / wm.num_batches / wm.batch_size / wm.horizon * replay_ratio = num_envs/640`。
512 环境时 WM/policy 时间是 `0.000s`，**一步都不训练**。
→ 定 1024。

### D5 评测口径按 Appendix F，分母 = `clip_len × Σ正权重 × dt`

= `130 × 5.0 × 0.02 = 13.0`。论文的 normalized return 就是"实际总奖励 / 这个数"。
→ 实测 0.8345，与论文 0.82 同量级，说明口径对齐。

### D6 PPO 对照用 `scripts/sm_env_patch.py` 统一打补丁

5 处差异（锚点 `pelvis`、删 `ee_body_pos`、只留 3 个 DR、删 `base_lin_vel`、奖励 `joint_limit=−2` + 删 `self_collisions`）散落修改易漏，集中成一个函数，评测脚本也调它。
→ 保证"训练"与"评测"用的是同一套配置。

### D7 两种方法的"迭代"含义不同，只能按墙钟比

- SM：`max_iterations` 是**环境步**（1 步 = 1024 环境 × 20 ms）；
- PPO：一迭代 = `24 步 × 1024 环境`。

PPO 若也跑 40000 迭代 = 983 M env-step ≈ 12.4 h，是 SM（41 M）的 1200 倍。
→ 曲线横轴用墙钟，并在 2.92 h 处画竖线（SM 结束时刻），标出 PPO 当时的值 0.335。

### D8 不为了画曲线重跑 SuperMimic

`supermimic_runner.py:650-658` 每次 save 覆盖 `actor.pt`/`world_model.pt`，没有历史 checkpoint；重训 3 h 只得到两个终点值。
→ 用"终点横线 + 误差带"表示 SM，PPO 用学习曲线，交点即"PPO 追平所需时间"。

### D9 训练前报参数、不擅自启停

用户明确要求（"训练任务以后你不要私自开启或终止，必须经过我的同意，每次训练前训练参数都要告诉我"）。
→ `docs/TRAINING_LOG.md` 每次训练前写参数卡；只有两种例外可以停：用户事先批准的自动停止规则命中，或用户明说停。

### D10 硬截止兜底

用户要求"十点之前训练必须结束"。
→ `scripts/watch_ppo.py --hard-stop-at 21:40`，30 s 粒度轮询，命中即 `SIGTERM` 并写 `STOP_TRIGGERED.json`（`reason: deadline`）。

---

## 二、踩坑（P）

### P1 驱动 535 → warp 看不到 GPU（硬门槛）

```
CUDA Toolkit 13.4, Driver 12.2 (insufficient CUDA driver version!)
```

PyPI 的 `warp-lang` 轮子用 CUDA **13.4** 编译，需 R580+ 驱动；`+cu12` 轮子只在 GitHub Releases。
→ 升 580.126.09（focal 源）。

### P2 `apt install nvidia-driver-580` 被 apt 挡回

```
Holding Back nvidia-compute-utils-580:amd64 rather than change nvidia-compute-utils:amd64
```

`nvidia-compute-utils-535` 提供了虚拟包 `nvidia-compute-utils`，apt 不肯换 provider。
→ 必须显式点名全部 580 包（`nvidia-driver-580 nvidia-compute-utils-580 nvidia-utils-580 libnvidia-gl-580 xserver-xorg-video-nvidia-580 libnvidia-cfg1-580 nvidia-dkms-580 nvidia-kernel-common-580 linux-headers-*`）。

### P3 `uv run` 会把 torch 换回 2.15.0（CUDA 13.2）

uv 按 lock 的基础集自动同步，`--extra cu126` 不带就会重新解析。
→ `export UV_NO_SYNC=1`。

### P4 `[tool.uv.sources]` 只对直接依赖生效

只在 supermimic 的 `pyproject.toml` 加 index + sources，`uv lock` 仍解析出 `torch 2.15.0`。
→ 必须在 `dependencies` 里加 `"torch>=2.14.0"`，再配 `[[tool.uv.index]]`（`explicit = true`）。

### P5 1024 envs + 默认 batch → OOM

```
torch.OutOfMemoryError: ... 4.79 GiB memory in use
```
→ 缩 `wm.num-batches 4`、`wm.batch-size 1024`、`policy.batch-size 1024`，并加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。

### P6 `csv_to_npz --render` 永远出不了视频

两个独立问题：`--render` 是 tyro bool，要写 `--render True`；就算写了，离线模式下 `run.link_artifact(...)` 抛 `NotImplementedError`（`wandb/sdk/wandb_run.py:3031`），脚本在渲染前退出。
→ 自写 `scripts/render_motion.py`（不依赖 wandb）。

### P7 `mediapy` 找不到 ffmpeg

`RuntimeError: Program 'ffmpeg' is not found`（mediapy 不走 `imageio-ffmpeg`）。
→ 把 venv 内 `imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2` 软链到 `~/.local/bin/ffmpeg`。

### P8 渲染长视频被 OOM killer 杀掉（EXIT 137）

400 帧 × 1440×2560×3 ≈ 4.4 GB 全攒内存。
→ 逐帧 `media.VideoWriter` 流式编码。

### P9 官方 `play.py` 离线跑不了

第一个字段是必填 `wandb_path`，内部 `wandb.Api().run(...)` + `download_model_dir(run)`。
→ 自写 `play_local.py`（mp4）/ `play_viewer.py`（viser 网页）/ `play_ppo.py`（PPO）。

### P10 "有时能翻完整，有时不能"——其实是重置相位随机

`sampling_mode` 默认 `return` → mjlab `external`：重置帧从分布里随机抽（`commands.py:440-452`），只有 `start` 固定第 0 帧。
证据：`--sampling external` 视频第 0/1/2 帧就是"单腿前踢"的中间姿态；`--sampling start` 第 5 帧站立、40 帧腾空、70 帧倒置、95 帧落地、130 帧站起。
→ 演示必须 `--sampling start`（脚本默认已改）。

### P11 脚本改 sampling 后报 RuntimeError

```
RuntimeError: runner sampling_mode='return' needs the motion command in 'external' mode
but the env was built with 'start'
```
runner 与 env 的 sampling 模式必须同时改：`runner_cfg.sampling_mode = "return" if sampling == "external" else sampling`。

### P12 评测分母漏乘 `dt`

第一版写成 `130 × 5.0 = 650`，分数被压小 50 倍（0.01 量级），误判为"策略完全失败"。
→ 正确分母 `130 × 5.0 × 0.02 = 13.0`。

### P13 强行在 clip 末尾切 episode，4 个回合被判 0 分

`motion_end` 本身带 `time_out=True`，环境会自动 reset 回第 0 帧；我额外切边界导致采样错位。
→ 完全依赖 `reset_buf` / `reset_terminated`。

### P14 PPO checkpoint 加载 size mismatch

```
size mismatch for mlp.0.weight: copying a param with shape torch.Size([2048, 160])
... current model is torch.Size([512, 160])
```
评测时没传对齐后的网络规模。
→ `--actor-hidden 2048 1024 512 256 --critic-hidden 256 128`。

### P15 py3.8 上 `def train_pids() -> list[int]` 报 TypeError

看门狗原本在设计上要兼容系统 python，但 `list[int]` 在 3.8 的注解求值阶段就炸。
→ 去掉返回类型注解；并且**必须用 venv 的 python 启动**（否则 eval 子进程没有 mjlab）。

### P16 训练日志被 MuJoCo Warp 警告刷爆

23 MB 里 68,378 行是 `solver iterations limit reached - please increase iterations beyond 10`，只有 686 行是进度。
→ `grep -v "solver iterations limit\|linesearch\|To disable the print warning"`；`wp_model.opt.warn_overflow=0` 关不掉（掩码在建模时固化）。

### P17 离线 wandb 无法上传 checkpoint

`[WARN] Checkpoint artifact log/prune failed: UsageError: No API key configured`。
→ 无害：本地 `logs/<task>/<ts>/{actor,world_model,critic}.pt` 已落盘。

### P18 "两个机器人"其实是 WM 幽灵

viser 画面里半透明淡蓝（`[0.5,0.5,0.8]`，alpha 0.8）的实体是**世界模型预测**，不是训练过程（`viewers.py:4` 注释 "predictions as ghost entities on top of the ground-truth simulation"）。
→ 用来肉眼检查 WM 准不准；训练本身不弹窗（`mjlab/envs/manager_based_rl_env.py:171` 只有 `[None, "rgb_array"]`，没有 human 模式）。

---

## 三、结论复核

- 维度自洽：71 = 13 + 2×29；35 = 6 + 29；670 = 580 + 30 + 60；actor 看 640。
- 奖励 8 项、权重与论文 Table A.2/A.3 一致；`joint_limit` 从 −10 改 −2、去掉 `self_collisions`、去掉 `push_robot`、去掉 `ee_body_pos`，均与论文一致。
- 评测分母 13.0、协议（start / 确定性 / 无噪声 / 20 回合）与 Appendix F 一致。
- 单卡 6 GB、2 h 55 m 到 0.8345，与论文 1×H100 3 h 到 >0.90 **同量级**，且训练量仅为 1/4 环境数、1/3 迭代数。