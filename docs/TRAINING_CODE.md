# 训练代码导读（TRAINING_CODE）

这份文档回答三个问题：**训练到底跑了哪些代码**、**每个文件负责什么**、**命令行参数都是什么意思**。
上游代码路径相对 `~/supermimic_ws/supermimic/` 与 `~/supermimic_ws/mjlab_research/`；`scripts/` 是本仓库新增的。

---

## 1. 一次训练的调用链（从命令行到梯度）

```
train.py                      ← 入口：解析参数、建环境、建 runner、跑循环
├─ tasks/env_cfgs.py          ← 从 mjlab 的 G1 tracking 配置派生出 SuperMimic 环境（改奖励、锚点、DR）
├─ ManagerBasedRlEnv          ← mjlab：MuJoCo Warp 并行仿真 + manager 式 obs/reward/termination
├─ runners/supermimic_runner.py
│   ├─ WorldModelEnv          ← 包一层：每步记 (state, action, sim_ctx) 进 replay buffer
│   │   ├─ representations.py     ← GenCoordRepresentation：状态表示、预测积分、目标窗口、可微奖励
│   │   └─ replay_buffer.py       ← 每环境一个环形 TensorDict（buffer_size=500）
│   ├─ learners/wm_learner.py     ← 世界模型训练：采样 batch → 自回归 rollout → 多步 loss → Adam
│   └─ learners/policy_learner.py ← 策略训练：想象 H=16 步 → 算 return → BPTT → actor/critic 梯度
└─ models.py                  ← Dynamics（MLP 动力学）+ MultiEncoderAE（actor）
```

一次迭代（`supermimic_runner.py:600` 的 `for step in range(max_iterations)`）里做三件事：

1. **collect**：`env.step(actions)` × `replay_ratio`，把经验写进 buffer；`collection time ≈ 0.55 s / 20 步`。
2. **WM update**：从 buffer 采 `wm.num_batches × wm.batch_size` 条，H=8 自回归，最小化状态/奖励/终止的预测误差；`≈ 2.63 s`。
3. **policy update**：用**世界模型**做 H=16 步想象 rollout，用预测奖励算 return，反传穿过整个世界模型更新 actor；`≈ 1.83 s`。

> 这就是 SuperMimic 和 PPO 的本质区别：PPO 的梯度只穿过"策略网络"，SuperMimic 的梯度要**穿过一个可微的物理模拟器**。所以它样本效率高 15 倍。

### 1.1 关键文件与行号

| 文件 | 关键位置 | 作用 |
|---|---|---|
| `src/supermimic/scripts/train.py` | `TrainConfig`（107 行） | 全部超参：`num_envs=4096`、`registry_name`、`motion_file`、`device` |
| `src/supermimic/runners/supermimic_runner.py` | `:65` 默认 `max_iterations=1_000_000`；`:174` `build_actor`；`:515-534` 推理链；`:600` 主循环；`:636` `total_it = max_iterations // log_interval`；`:650-658` 存 `world_model.pt` / `actor.pt` | 训练主循环 |
| `src/supermimic/envs/world_model_env.py` | `:25` `max_step_reward`；`:73` `reset`；`:84` `step`；`:94` 可微奖励；`:186` `sample_start` | 环境包装 |
| `src/supermimic/representations.py` | `:99-111` goal 维度常量；`:410` `compute_wm_reward_from_reference`；`:453` `GenCoordRepresentation`；`apply_prediction` 半隐式积分 | 状态/目标/奖励的表示 |
| `src/supermimic/models.py` | `:46` `Dynamics`；`:104` `MultiEncoderAE` | 网络结构 |
| `src/supermimic/learners/wm_learner.py` | `:101` `update` / `:110` `_update_from`；`_compiled_represent / _compiled_rollout / _compiled_compute_losses`，`max_norm=1.0` | WM 训练 |
| `src/supermimic/learners/policy_learner.py` | 202 行 | 策略训练（BPTT + critic） |
| `src/supermimic/tasks/task_spec.py` | `build_actor_obs_td`、`make_motion_task` | 组装 actor 输入（history + goal_*） |
| `src/supermimic/tasks/env_cfgs.py` | `:193-194` 改奖励 | 环境配置 |
| `src/supermimic/replay_buffer.py` | 16 行起 | 环形 buffer |
| `src/supermimic/scripts/play.py` | 152 行 | 官方回放（依赖 wandb，**离线不可用**） |
| `mjlab_research/src/mjlab/scripts/csv_to_npz.py` | `MotionLoader` + `main(...)` | CSV → npz（29 关节名硬编码） |
| `mjlab_research/src/mjlab/tasks/tracking/mdp/{rewards,terminations,commands}.py` | 奖励/终止/重置相位 | 真仿真实现 |

---

## 2. 训练命令与参数表

```bash
cd ~/supermimic_ws/supermimic
export UV_NO_SYNC=1
MUJOCO_GL=egl uv run python src/supermimic/scripts/train.py SuperMimic-GenCoord-G1 \
  --motion-file ~/supermimic_ws/motions/webster.npz --num-envs 1024 \
  --runner.buffer-size 500 --runner.wm.num-batches 4 --runner.wm.batch-size 1024 \
  --runner.policy.batch-size 1024 --runner.policy.horizon 16 \
  --runner.max-iterations 40000 --runner.save-interval 500 --runner.log-interval 20 \
  --runner.run-name webster
```

| 参数 | 默认 | 本次 | 说明 |
|---|---|---|---|
| `SuperMimic-GenCoord-G1` | — | — | 位置参数（task id）；另一个是 `SuperMimic-MaxCoord-G1` |
| `--motion-file` | `None` | `webster.npz` | 本地 npz；给了它就会把 `registry_name` 置空，不去 wandb 拉动作 |
| `--num-envs` | 4096 | **1024** | 必须 ≥ 640 否则不训练（见 `RTX4050_6G_TRAINING.md`） |
| `--runner.buffer-size` | 1000 | **500** | 每环境环形步数 |
| `--runner.wm.num-batches` | 10 | **4** | WM 每步更新几个 batch |
| `--runner.wm.batch-size` | 2048 | **1024** | WM batch |
| `--runner.policy.batch-size` | 4096 | **1024** | 想象 batch |
| `--runner.policy.horizon` | 16 | **16** | BPTT 长度 |
| `--runner.max-iterations` | 1e6 | **40000** | **环境步数**，不是"更新次数" |
| `--runner.save-interval` | 1000 | **500** | 覆盖式保存 |
| `--runner.log-interval` | 20 | 20 | 日志行间隔；`屏幕上 N/total_it` 的 total 只是 `max_iterations//log_interval` |
| `--runner.run-name` | 自动 | `webster` | 目录名 |

**恢复训练**：官方没有 `--resume`。手动恢复需自己 `torch.load` 三个 pt 并塞回 runner（本仓库未做）。

---

## 3. 本仓库新增脚本

### 3.1 回放 / 渲染

| 脚本 | 作用 | 主要参数 |
|---|---|---|
| `scripts/play_local.py` | 加载本地 `world_model.pt`+`actor.pt`，渲染 mp4 | `--task --log-dir --motion-file --out --steps --sampling --no-noise --height --width --ssaa --fps --qp --distance --device` |
| `scripts/play_viewer.py` | viser 网页实时看（端口固定 8080），实色=真物理、淡蓝 ghost=WM 预测 | `--task --log-dir --motion-file --viewer --sampling --no-noise --num-steps-rollout` |
| `scripts/play_ppo.py` | 加载 PPO checkpoint 渲染 mp4（同相机/分辨率，便于对比） | `--ckpt --motion-file --out --steps --height --width --ssaa --fps --qp --actor-hidden --critic-hidden` |
| `scripts/render_motion.py` | 只播参考动作（不看策略），用来做 reference 视频 | `--out --width --height --distance --elevation --azimuth --slow` |

**默认值**：`--height 720 --width 1280 --ssaa 2 --qp 16`（渲染 1440×2560 再 2×2 面积降采样，输出 720p）。`--sampling` 默认 `start`（从第 0 帧开始，演示必须这样），可选 `external`（训练同款随机相位）/`uniform`。`--no-noise` 关观测噪声。

### 3.2 评测

| 脚本 | 作用 | 主要参数 |
|---|---|---|
| `scripts/eval_compare.py` | Appendix-F 口径评测，`--kind supermimic` 或 `ppo` | `--kind --log-dir --ckpt --motion-file --episodes --num-envs --max-steps --per-term --actor-hidden --critic-hidden --out` |
| `scripts/eval_sweep.py` | 扫一个 run 目录下所有 checkpoint（按 stride），x 轴取文件 mtime 换算墙钟 | `--run-dir --motion-file --stride --episodes --num-envs --out` |
| `scripts/trace_root.py` | 记录根部轨迹（真值 vs 参考），用于轨迹图 | `--kind --log-dir --ckpt --motion-file --out --steps --num-envs --episodes` |

`eval_compare.py` 的归一化：

```python
denom = clip_len * sum(positive_weights) * step_dt   # 130 * 5.0 * 0.02 = 13.0
norm_return = episode_reward_sum / denom
```

`--per-term` 会额外输出每项奖励占其上限的比例（读 `reward_manager._step_reward` / `_term_names` / `_term_cfgs[i].weight`）。

### 3.3 出图 / 出片

| 脚本 | 作用 |
|---|---|
| `scripts/make_curve.py` | 对比曲线（上：return；下：失败率 + episode 长度），输出 png/pdf/csv |
| `scripts/make_terms_fig.py` | 四格：逐项占比条形图、x(t)、z(t)、侧视 x–z 轨迹 |
| `scripts/compose_sbs.py` | 两个视频左右拼接 + 打分标签（`--left-score/--right-score`） |
| `scripts/compose_grid.py` | 单个视频切成多格/慢放（`--stretch`） |

### 3.4 PPO 基线

| 脚本 | 作用 | 主要参数 |
|---|---|---|
| `scripts/sm_env_patch.py` | **核心**：把 mjlab 的 PPO 环境改成与 SuperMimic 一致（锚点 pelvis、删 `ee_body_pos`、只留 3 个 DR、删 `base_lin_vel`、奖励 −2/删自碰撞、网络规模） | 被下面两个脚本调用 |
| `scripts/train_ppo_baseline.py` | 跑 PPO（rsl_rl + mjlab） | `--task --motion-file --num-envs --max-iterations --save-interval --actor-hidden --critic-hidden --run-name --log-root --logger` |
| `scripts/watch_ppo.py` | 定时评测最新 checkpoint；命中阈值连续 N 次或到硬截止就停训练 | `--interval --min-return --max-fail --patience --hard-stop-at --out --flag` |
| `scripts/post_train.sh` | 训练结束后自动：扫 checkpoint → 选最佳 → 渲染 → 画图 → 拼视频 → 写报告 | — |
| `scripts/start_watch.sh` | 用 `setsid nohup` 启动看门狗（避免 pkill 误杀 shell） | — |
| `scripts/snapshot_ckpts.sh` | 按 mtime 每 15 s 拷一份权重（上游覆盖式保存的补丁方案，本次未用） | — |

---

## 4. 训练时看什么

```bash
# 当前迭代
grep "Learning iteration" /tmp/train.log | tail -1

# 过滤 MuJoCo Warp 的 solver 警告（会淹没日志）
tail -f /tmp/train.log | grep -v "solver iterations limit\|linesearch\|disable the print warning"

# TensorBoard
./mjlab_research/.venv/bin/tensorboard --logdir logs_ppo --port 6006
```

日志里有三块：`Collection time`（采集）、`WM Learning time`（世界模型）、`Policy Learning time`（策略）。三者之和决定 s/步。

评价指标（每 `log-interval` 行）：

| 指标 | 含义 | 好结果 |
|---|---|---|
| `Policy/reward` | 想象 rollout 的平均回报 | 单调上升到平台（本次 0.37 → 29.2） |
| `error_joint_pos` | 关节角跟踪误差 | < 0.5 rad |
| `error_anchor_rot` | 根部朝向误差 | 前空翻 360° 时接近 0（**站着不动会是 3.14**） |
| `error_anchor_pos` | 根部位置误差 | < 0.1 m |
| `Loss/state` | 世界模型状态预测 loss | 0.005 量级 |

---

## 5. 常见改动的位置

| 想改什么 | 改哪里 |
|---|---|
| 换参考动作 | `--motion-file`（多 clip 可传 glob 或逗号分隔） |
| 换 environment 数 / batch | 命令行 `--num-envs --runner.*` |
| 改奖励权重 | `supermimic/src/supermimic/tasks/env_cfgs.py:193-194` 附近；真仿真对应 `mjlab_research/.../tracking_env_cfg.py:209-254`；可微副本 `utils/tracking_reward.py:44` |
| 改终止阈值 | `mjlab_research/src/mjlab/tasks/tracking/mdp/terminations.py` |
| 改网络宽度 | `--runner.actor-hidden-dims`、`--runner.dynamics-hidden-dims`、`--runner.critic-hidden-dims` |
| 改相机 | `play_*.py` 的 `--distance --height --width`，或 `viewers.py` 的 `ViewerConfig` |
| 改随机化 | `supermimic/src/supermimic/sim_context.py:20-22` |