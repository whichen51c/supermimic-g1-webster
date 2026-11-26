# 训练记录（TRAINING_LOG）

规则：每次启动训练前，先把参数卡发给用户并得到同意；训练结束（正常结束、提前停止、或用户中止）后把结果补记到本文件。

---

## 2026-11-26 14:05 · PPO-Sim baseline（进行中）

**目的**：与已训好的 SuperMimic（`logs/SuperMimic-GenCoord-G1/2026-11-19_18-08-08`，40000 步 / 2h55m / norm_return 0.8345）做同动作、同协议对照。

| 项 | 值 |
|---|---|
| 任务 | `Mjlab-Tracking-Flat-Unitree-G1`（mjlab_research `6ea3e57`） |
| 参考动作 | `~/supermimic_ws/motions/webster.npz`（130 帧 / 50 fps / 2.6 s） |
| 并行环境 | 1024 |
| 迭代预算 | 25700（≈ 8.5 h，1.0–1.2 s/迭代，1024×24 = 24576 样本/迭代） |
| 保存间隔 | 每 500 迭代 → `model_500.pt` … |
| 网络 | actor `2048-1024-512-256`，critic `256-128`（对齐 SuperMimic 宽度） |
| 观测 | actor 157 维、critic 286 维（对齐后，见 `sm_env_patch.py`） |
| PPO 超参 | mjlab 默认：lr 1e-3 adaptive、5 epochs、4 minibatches、24 steps/env |
| 环境补丁 | `sm_env_patch.apply_supermimic_env_patch`：删 `self_collisions`、`joint_limit=-2`、anchor=`pelvis`、删 `ee_body_pos` 终止、只留 3 项随机化、actor 去 `base_lin_vel` |
| 启动命令 | `cd ~/supermimic_ws/mjlab_research && UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ~/supermimic_ws/motions/train_ppo_baseline.py --motion-file ~/supermimic_ws/motions/webster.npz --num-envs 1024 --max-iterations 25700 --save-interval 500 --run-name ppo8h` |
| 输出 | `~/supermimic_ws/logs_ppo/g1_tracking/2026-11-26_14-05-36_ppo8h/`，日志 `/tmp/ppo_8h.log` |
| 提前停止 | 用户批准：每 30 min 评最新 checkpoint，若 return ≥ 0.815 且失败率 ≤ 5% 连续 2 次 → 自动停止 |
| 监控 | `~/supermimic_ws/motions/watch_ppo.py`，日志 `/tmp/watch_ppo.log`，结果 `figs/ppo_watch.jsonl`，触发标记 `figs/STOP_TRIGGERED.json` |

**结果**：待填。