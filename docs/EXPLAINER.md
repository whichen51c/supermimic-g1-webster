# SuperMimic 小白逐层讲解（结合本机代码）

> 本文对应本机真实环境：`~/supermimic_ws/supermimic`（论文方法本体，31 个 py / 5922 行）
> + `~/supermimic_ws/mjlab_research`（底层仿真库 mjlab 1.6.0，约 11 万行）。
> 所有行号均可在这些文件里直接跳转核对。

---

## 目录

- [第 0 层：三个角色](#第-0-层三个角色)
- [第 1 层：为什么需要世界模型](#第-1-层为什么需要世界模型)
- [第 2 层：一次训练迭代干三件事](#第-2-层一次训练迭代干三件事)
- [第 3 层：状态表示 71 / 68 / 35](#第-3-层状态表示-71--68--35)
- [第 4 层：世界模型本体](#第-4-层世界模型本体)
- [第 5 层：世界模型怎么训](#第-5-层世界模型怎么训)
- [第 6 层：策略怎么训（真正的 RL）](#第-6-层策略怎么训真正的-rl)
- [第 7 层：目标 670 维从哪来](#第-7-层目标-670-维从哪来)
- [第 8 层：一次 step 的完整调用栈](#第-8-层一次-step-的完整调用栈)
- [第 9 层：翻跟头为什么需要 reward sampler](#第-9-层翻跟头为什么需要-reward-sampler)
- [第 10 层：训练为什么不弹仿真窗口](#第-10-层训练为什么不弹仿真窗口)
- [第 11 层：训练产物清单](#第-11-层训练产物清单)
- [第 12 层：三种展示仿真结果的方式](#第-12-层三种展示仿真结果的方式)
- [第 13 层：五个可以亲手做的实验](#第-13-层五个可以亲手做的实验)
- [第 14 层：本机踩过的坑](#第-14-层本机踩过的坑)

---

## 第 0 层：三个角色

| 角色 | 干什么 | 代码 |
|---|---|---|
| **运动员**（actor / 策略） | 输入"我现在什么样 + 接下来 0.2 秒该像什么"，输出 29 个关节目标角 | `supermimic/models.py` → `MultiEncoderAE` |
| **教练**（world model / 世界模型） | 一个神经网络，模仿 MuJoCo：给状态+动作，报下一帧状态 | `supermimic/models.py` → `Dynamics` |
| **裁判**（reward） | 给"和参考动作有多像"打分 | `supermimic/utils/tracking_reward.py:44` |

一句话：**传统 RL 是在真物理引擎里蒙对错；SuperMimic 是先训一个可求导的"物理替身"，让策略在替身脑子里练，梯度能一路传回去。**

---

## 第 1 层：为什么需要世界模型

真物理引擎（MuJoCo Warp）是编译好的 GPU kernel：给状态和动作，返回下一帧，**但不可导**。

```
策略 --动作--> 物理引擎 --下一帧--> 奖励
                  ↑ 梯度在这里断掉
```

PPO 只能靠统计哪招好，信息利用率低。论文对比：SONIC 用 128×L40 训 7 天；SuperMimic 单卡 H100 3 小时超过它，GPU-hours 降 1000 倍。

世界模型是纯 PyTorch MLP → 处处可导 → `loss.backward()` 能穿过它回到策略权重。代价是它不可能 100% 准，策略会"钻空子"，所以 WM 必须和策略一直联合训练。

---

## 第 2 层：一次训练迭代干三件事

```
① collect   真仿真跑 N 个 G1，存 (状态, 动作, sim_ctx) 进 buffer       ← 你日志里的 Collection time
② WM.train  抽 4×1024 条轨迹，自回归预测 8 步，和真值比 MSE，反传      ← WM Learning time
③ Policy.train 抽 1024 个起点，在 WM 里想 16 步，用奖励打分，反传穿回策略  ← Policy Learning time
```

本机实测：WM 2.63s / Policy 1.83s / collect 0.55s（每 20 step 一轮）。**收集只占 10%**——学习挤占试错，这正是它快的原因。

---

## 第 3 层：状态表示 71 / 68 / 35

`representations.py:453` → `GenCoordRepresentation`。

### 3.1 完整状态 71 维

```
root_pos(3) + root_quat(4) + qj(29) + root_lin_vel(3) + root_ang_vel(3) + vj(29) = 71
```

### 3.2 喂给 WM 的表示 68 维

```python
# rep state: [z(1), g_b(3), v_b(3), w_b(3), qj(29), vj(29)] = 68
```

- **扔掉绝对 x/y**：机器人可站在任何位置，绝对坐标会让网络浪费容量。
- **换成 z + g_b（重力方向在身体系的 3 分量）**：重力在世界系恒为 `(0,0,-1)`，转到身体系就免费得到"倾斜程度"——站着 `(0,0,-1)`、倒立 `(0,0,+1)`、侧躺 `(±1,0,0)`，而且自动消掉 yaw 的无关性。

### 3.3 输出 35 维"加速度增量"

```python
prediction_dim = 6 + 29   # [Δv_b(3), Δw_b(3), Δvj(29)]
```

网络不预测位置，只预测速度变化量，位置由 `apply_prediction` 积分算出：

```python
next_qj      = qj + (vj + c * dvj) * dt
v_global     = quat_apply(root_quat, next_v_cur)
next_root_pos  = root_pos + v_pose * dt
next_root_quat = quat_integrate(root_quat, w_pose, dt)
next_g_b     = quat_apply_inverse(next_root_quat, world_down)
```

**关键**：让网络只学"力学"，物理公式负责"这速度会把你带到哪"，保证 kinematically consistent，误差不会累积成"漂到外太空"。

### 3.4 33 维 sim_ctx

日志：`Sim Context: 33 dim (['foot_friction', 'base_com', 'encoder_bias'])`。

真仿真每次重置会随机化摩擦/质心/编码器偏差（domain randomization）。WM 若不知道这些参数就学不准，所以把它们作为额外输入，并在 WM 里也随机采样 → 策略学到鲁棒动作（零样本迁移真机的关键之一）。

---

## 第 4 层：世界模型本体

`models.py:46`：

```python
self.mlp = build_mlp(
    self.num_rep_state + num_actions + sim_ctx_dim,   # 68 + 29 + 33 = 130
    hidden_dims,                                      # (2048, 2048, 2048)
    output_dim=representation.prediction_dim,         # 35
)

def proc(self, action):
    return action * self.action_scale + self.action_offset   # 原始输出 → 关节目标角

def forward(self, rep_state, action, aux_state, sim_ctx):
    state_norm  = self.state_normalizer(rep_state)
    action_norm = self.action_normalizer(self.proc(action))
    x = torch.cat([state_norm, action_norm, sim_ctx], dim=-1)   # 130
    prediction = self.mlp(x).float()                            # 35
    return self._apply_prediction(aux_state, rep_state, prediction, self.dt)
```

130 → 2048 → 2048 → 2048 → 35，约 1700 万参数（`world_model.pt` 35MB，对得上）。

---

## 第 5 层：世界模型怎么训

`learners/wm_learner.py:110`：

```python
for td in batches:                                   # 4 个批次
    full_states  = td["state"]                       # (1024, 9, 71) 真值
    actions      = td["action"]                      # (1024, 8, 29)
    init_rep     = self._compiled_represent(full_states)[:, 0, :]
    pred_rep, pred_aux = self._compiled_rollout(     # 自回归推 8 步
        init_rep, actions, init_aux, sim_ctx)
    loss, group_mse = self._compiled_compute_losses( # 分块加权 MSE
        pred_rep, pred_aux, all_rep_states[:, 1:], all_aux_states[:, 1:])
    _optimize_step(self.optimizers, loss, self._all_params, max_norm=1.0)
```

三个细节：

1. **自回归 8 步**：单步预测太容易，误差 0.001 学不到东西；推 8 步误差指数放大，只有真的学到动力学才撑得住。
2. **每个通道有自己的容差**（`nominal_error_joint_pos` 等）：根位置差 1cm 无所谓、关节差 1cm 就骨折，不归一化网络会偷懒。
3. **`torch.compile` + CUDA graph**：所以第一次迭代 25 秒（编译），之后 0.25s/step。

---

## 第 6 层：策略怎么训（真正的 RL）

`learners/policy_learner.py`，核心 20 行：

```python
for t in range(cfg.horizon):                        # horizon=16 步 = 0.32 秒
    actions = self._rollout_actor(obs)              # 运动员出招
    next_obs, reward, term_prob = self.wm_env.step(actions)   # 教练预测 + 裁判打分
    ret = ret + cfg.gamma**t * survival * reward
    survival = survival * (1 - term_prob)           # 摔了就归零
    obs = next_obs
ret = ret + self._bootstrap(obs, survival, term_prob)   # critic 兜最后一步的估值
loss = (-ret + aux_loss).mean()
```

- 全程**不碰真仿真**，只在 WM 里想象 0.32 秒；
- `survival` 防止"翻一半摔死但前半段分很高"；
- `critic` 是估值网络，补 16 步之后的价值（value function）；
- 因为 actor→Dynamics→reward 全可导，`loss.backward()` 一路穿回 actor。

与 PPO 的唯一本质区别：

```
PPO:        loss = -log π(a|s) * A     ← A 是采样统计，不可导
SuperMimic: loss = -ret                ← ret 由可微模型算出，可解析求导
```

`horizon=16` 不是"只能想这么远"，而是可微反传显存随长度线性涨，16 步刚好塞进 6GB。

---

## 第 7 层：目标 670 维从哪来

`representations.py:99-106, 190`：

```
580 = 10 帧 × (29 关节角 + 29 关节速度)   ← 未来 0.2 秒关节该怎么动
 30 = 10 帧 × 3  (rel_pos)              ← 参考根相对我的位置
 60 = 10 帧 × 6  (rel_ori, rot6d)       ← 参考根相对我的朝向
--- 合计 670
```

三个设计点：

1. **看未来 10 帧（0.2 秒）**：只看当前帧时，"该起跳了"和"站着"状态几乎一样，必须给前瞻。
2. **rel_pos 相对表示**：平移不变，换起点也能用。
3. **actor 只看 640 维（670 − 30）**：位置信息只给裁判，不给策略，**防止策略"走到那个点就算赢"而不真翻**。

### 7.1 编码器把 670 压成 32 维

```
goal(670) ──encoder(3×MLP)──> latent(32) ──┐
                                            ├──decoder──> action(29)
当前观测(93) ───────────────────────────────┘
```

`latent_bc_weight`：强制不同任务编码器对同一状态产生相似 latent（latent 行为克隆），让 decoder 的技能可迁移。

---

## 第 8 层：一次 step 的完整调用栈

```text
SuperMimicRunner.step()                       runners/supermimic_runner.py
├─ obs = env.get_observations()               真 MuJoCo 出观测
│    ├─ full_state(71)
│    ├─ actor_obs(93) = 重力3 + 角速度3 + 关节角29 + 关节速度29 + 上步动作29
│    └─ goal(670)
├─ actions = actor(actor_obs, goal)           29 个目标关节角
├─ obs2, reward, done = env.step(actions)     真物理推 0.02 秒
├─ buffer.add(...)                            存回放池
├─ reward_sampler.update(reward)              记录"哪一帧开始容易拿高分"
└─ if 该训练了: WM.update(...) / Policy.update(...)
```

---

## 第 9 层：翻跟头为什么需要 reward sampler

webster.npz 只有 130 帧（2.6s），真正腾空翻转约 0.5s（25 帧）。均匀随机重置时，1024 个机器人里只有约 200 个能抽到翻转段 → 梯度信号极其稀疏。

`runners/reset_sampling.py`（153 行）：记录哪些帧回报高（难但值得练），下次多从那儿重置。你日志里 `error_*` 降得快，一半功劳给它。

---

## 第 10 层：训练为什么不弹仿真窗口

三个原因，都不是 bug：

1. **`render_mode` 只有 `None` / `"rgb_array"`**（`mjlab/envs/manager_based_rl_env.py:171`）。mjlab 没有"实时 OpenGL 窗口"这个模式；要窗口得用 viser（浏览器）或 native viewer（另写脚本）。
2. **训练用 `MUJOCO_GL=egl` 离屏渲染**：物理算在 GPU 上，不需要显示；渲染窗口要同步拷贝显存→屏幕，会拖慢几十倍。
3. **6GB 显存**：训练已吃 3.6–3.9GB，再开渲染上下文很容易 OOM。

所以"弹窗"是 **play/demo 脚本**的功能，不是训练的功能。

---

## 第 11 层：训练产物清单

跑完一次训练，`~/supermimic_ws/supermimic/logs/SuperMimic-GenCoord-G1/<时间戳>/` 里会有：

| 文件 | 大小 | 是什么 | 有什么用 |
|---|---|---|---|
| `actor.pt` | 39MB | **策略网络权重**（MultiEncoderAE：编码器+解码器） | 真正"会翻跟头"的那个网络；仿真回放、真机部署、导出 ONNX 都用它 |
| `world_model.pt` | 35MB | **世界模型 bundle**（Dynamics MLP + 归一化统计 + representation 配置） | ① `play` 时需要一个 WM 环境来跑策略（即使只做仿真回放）；② 想继续微调/迁移必须带上它；③ 研究"模型预测多准"时用它 |
| `critic.pt` | 0.9MB | 估值网络 V(s) | **只用于训练**（bootstrap/GAE）。回放不需要；想接着训才要 |
| `../wandb/` | 5.8MB | wandb 离线日志（离线模式下不会上传） | 曲线在 `wandb sync` 后能看；不影响回放 |

另外两个时间戳目录 `17-55-08` / `17-58-20` / `18-00-10` / `18-03-05` 是冒烟测试和调参测试留下的，可以删。

> 想部署到真机：`runners/exporter.py` 里有 `export_actor_as_onnx()`（每个 encoder 导一个 `policy_<task>.onnx`，带 metadata），但它**没有独立命令行入口**，需要自己写十几行调用；导出的 ONNX 再走 `unitreerobotics/unitree_rl_mjlab` 的 deploy 流程。

---

## 第 12 层：三种展示仿真结果的方式

### 方式 A：离屏渲染成 mp4（最稳、最适合发人看）

```bash
cd ~/supermimic_ws/supermimic
UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ~/supermimic_ws/motions/play_local.py \
  --log-dir  logs/SuperMimic-GenCoord-G1/<时间戳> \
  --motion-file ~/supermimic_ws/motions/webster.npz \
  --out ~/supermimic_ws/motions/webster_policy.mp4 \
  --steps 260
```

`play_local.py` 是我写的离线版 `play.py`（官方版强制走 `wandb.Api().run()`，离线跑不了）。它：加载 env → 载入 WM+actor → 真仿真跑 260 步 → 逐帧存图 → 写 mp4（50fps，即 5.2 秒）。

### 方式 B：浏览器里的实时 3D 查看器（interactive）

```bash
cd ~/supermimic_ws/supermimic
UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ~/supermimic_ws/motions/play_viewer.py \
  --log-dir logs/SuperMimic-GenCoord-G1/<时间戳> \
  --motion-file ~/supermimic_ws/motions/webster.npz
# 打开 http://localhost:8080
```

这是我写的 `play_viewer.py`（已用冒烟 checkpoint 验证：服务起在 `*:8080`，退出码 0）。浏览器里可以：拖视角、切任务、暂停/步进、同时看"参考动作 vs 实际动作"。

### 方式 C：桌面原生 MuJoCo 窗口

```bash
cd ~/supermimic_ws/supermimic
UV_NO_SYNC=1 MUJOCO_GL=glx uv run python ~/supermimic_ws/motions/play_viewer.py \
  --log-dir logs/SuperMimic-GenCoord-G1/<时间戳> \
  --motion-file ~/supermimic_ws/motions/webster.npz \
  --viewer native
```

`--viewer native` 走 `SuperMimicNativeViewer`，需要 `DISPLAY`（你现在有 Xorg 会话，应该可以直接弹窗）。注意用 `MUJOCO_GL=glx`（不是 egl）。

### 方式 D（对照用）：只看参考动作本身

```bash
cd ~/supermimic_ws/supermimic
UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ~/supermimic_ws/motions/render_motion.py \
  ~/supermimic_ws/motions/webster.npz
```

把 npz 里的参考轨迹逐帧摆姿势渲染成 `webster.mp4`——不跑物理。用来确认"我的参考动作本身是对的"。

---

## 第 13 层：五个可以亲手做的实验

1. **看世界模型多准**：`grep "Loss/state" /tmp/train_webster.log | tail -5`。一直降=学到动力学；反而涨=策略在钻空子。
2. **理解 num_envs 门槛**：`should_train = num_envs/640`。小于 640 时一步都不训练（跑 512 envs 时 WM/policy 时间全是 0.000s 就是这个）。
3. **改奖励严格度**：把 `mjlab/tasks/tracking/tracking_env_cfg.py` 里 `motion_body_ang_vel` 的 `std` 从 3.14 改小 → 转速必须更贴参考。
4. **删奖励看作弊**：取消注释 `supermimic/tasks/env_cfgs.py:193` 的 pop root_pos，重训 10 分钟，机器人会开始乱飘。
5. **改 horizon**：`--runner.policy.horizon 8` → 更快更省显存，但动作"短视"（起跳不蓄力）。

---

## 第 14 层：本机踩过的坑

| 坑 | 现象 | 解法 |
|---|---|---|
| uv 自动同步 | `uv run` 把 torch 换回 2.15/CUDA13，下载几百 MB | `export UV_NO_SYNC=1` |
| warp 看不到 GPU | `wp.get_cuda_devices()` 返回 `[]`，报 `Driver 12.2 insufficient` | 驱动升到 580（PyPI 版 warp 用 CUDA 13.4 编译） |
| `csv_to_npz --render` | 报 `Missing value for argument` | tyro bool 必须写 `--render True` |
| wandb 离线 | `link_artifact` 抛 `NotImplementedError`，`--render` 永远拿不到视频 | 用我的 `render_motion.py`（不碰 wandb） |
| ffmpeg 缺失 | `mediapy.read_video` 报 `Program 'ffmpeg' is not found` | 软链 `~/.local/bin/ffmpeg` 到 venv 里 `imageio_ffmpeg` 的二进制 |
| 512 envs 不训练 | WM/policy time 全是 0.000s | `< 640` 时该轮跳过训练，改 1024 |
| 1024 envs OOM | `OutOfMemoryError: 4.79 GiB in use` | 降 `buffer-size 500 / wm.num-batches 4 / wm.batch-size 1024 / policy.batch-size 1024 / horizon 16` |
| checkpoint 上传失败 | `Checkpoint artifact log/prune failed: No API key` | 无害，本地文件已存；上传需 `wandb login` |

---

*生成时间：2026-11-19；对应训练 run：`logs/SuperMimic-GenCoord-G1/2026-11-19_18-08-08`*