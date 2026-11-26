# SuperMimic vs PPO-Sim：单动作（韦伯斯特前空翻）对照实验报告

生成时间：2026-11-26
机器：单卡 RTX 4050 Laptop（6 GB，sm_89），i5-13500HX，Ubuntu 20.04，驱动 580.126.09

---

## 1. 结论（一句话）

在**同一条动作、同一套奖励/终止/随机化、同样 1024 环境、同一张卡**上：

- **SuperMimic 用 2 小时 55 分把归一化回报做到 0.8345**（失败率 0%，几乎整段跟完 129/130 帧）；
- **PPO-Sim 用 7 小时 03 分才到 0.5802**（失败率 5%，存活 125/130）；
- 折算成“每 GPU·小时得分”：**SuperMimic 0.286，PPO 0.082，快 3.5 倍**；
- 折算成“达到 0.83 所需样本”：SuperMimic **4100 万**环境步，PPO 到 6.27 亿步仍只有 0.58 —— **量级差 15 倍以上**。

方向和论文 Fig. 4a 一致：论文里 SuperMimic 1.2 h → 0.82，PPO-Sim 18 h 才 0.60–0.72（1/4/8 卡）。
我们的 PPO 数字偏低是预期的，因为我们只有 1024 环境（论文 8192）、单卡 6 GB。

![对比曲线](figs/ppo_vs_supermimic.png)

---

## 2. 硬数据

| 指标 | SuperMimic | PPO-Sim |
|---|---|---|
| 任务 | `SuperMimic-GenCoord-G1` | `Mjlab-Tracking-Flat-Unitree-G1` |
| 参考动作 | `motions/webster.npz`（130 帧 @50 Hz，2.6 s） | 同左 |
| 并行环境 | 1024 | 1024 |
| 墙钟时间 | **2 h 55 m** | **7 h 35 m**（含被硬截止截停，最后有效点 7.03 h） |
| 梯度信号 | 世界模型反传（解析梯度） | GAE + PPO clip |
| 总环境步（真实） | 40000 步 × 1024 = **4100 万** | 25500 迭代 × 24 步 × 1024 = **6.27 亿** |
| 归一化回报 | **0.8345 ± 0.0125** | **0.5802 ± 0.1398** |
| 失败率 | **0 %** | 5 %（最好点）/ 20 %（末点） |
| 平均存活 | 129.0 / 130 | 125.2 / 130（最好点） |
| 每 GPU·小时得分 | **0.286** | **0.082** |

### PPO 完整学习曲线（14 个 checkpoint，Each 20 回合、16 环境、干净开局）

| 迭代 | 墙钟(h) | 归一化回报 | 失败率 | 存活 |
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

**曲线形状**：0.02 → 0.40 用 8000 迭代（“学会翻”这一关，陡）；0.40 → 0.58 用了 17500 迭代（“翻得准”这一关，缓且抖）。16000 处有一次明显回落（0.525 → 0.407），之后重新爬升。

---

## 3. 视频

| 文件 | 内容 |
|---|---|
| `figs/side_by_side.mp4` | **左 SuperMimic / 右 PPO**，同帧并排，1280×360 @50 fps，5.2 s（两段都是同样 260 帧、同样相机、同样画质，带标签） |
| `figs/ppo_best_policy.mp4` | PPO 最佳 checkpoint（iter 24000）推理，1280×720 @50 fps，260 帧（5.2 s，2 次完整翻转） |
| `figs/sm_policy_parity.mp4` | SuperMimic 策略推理，同参数重渲的对照版（1280×720 @50 fps，260 帧） |
| `motions/webster_policy_hd.mp4` | SuperMimic 策略推理（早先版本，32 s 慢动作） |

肉眼结论：两边都能完成**完整前空翻**（助跑下蹲 → 腾空 → 倒置 → 坐地缓冲 → 起身）。
差别在**细节质量**：PPO 的落地更重、上身更晃、起跳前摇晃更多；SuperMimic 的躯干朝向和关节轨迹更贴参考动作。这与 0.58 vs 0.83 的分数差、以及 `error_joint_pos` 差 0.2 rad 是一致的。

---

## 4. 公平性：对齐了什么，没对齐什么

**已对齐（PPO 侧通过 `motions/sm_env_patch.py` 逐项打补丁）**

1. 奖励：`joint_limit.weight = -2.0`（mjlab 默认 −10）、移除 `self_collisions`；
2. 网络：actor (2048, 1024, 512, 256)，critic (256, 128)；
3. 终止项：与 SuperMimic 相同的 4 项，移除 `ee_body_pos`；
4. 锚点刚体：`pelvis`（mjlab 默认 `torso_link`）；
5. 域随机化：只保留 `foot_friction / base_com / encoder_bias`，移除 `push_robot`；
6. actor 观测：移除 `base_lin_vel`（157 维）；
7. 并行环境数：1024（与 SuperMimic 相同）；
8. 参考动作、终止阈值、评测协议（干净开局、确定性动作、无噪声、20 回合、分母 = 130 × 5.0 × 0.02 = 13.0）。

**没能对齐（必须写进结论的局限）**

1. **观测结构不同**：SuperMimic 的 actor 看 640 维“未来 10 帧目标 + 编码器 latent”，PPO 的 actor 只有 157 维本体感受 + 紧凑的参考命令。这不是疏忽，是两种方法的固有差异，但确实让 PPO 的信息更少。
2. **critic 信息量不同**：SuperMimic 的 critic 是特权信息 + 世界模型；PPO 的 critic 286 维。
3. **环境数**：论文 PPO-Sim 用 8192，我们 1024（6 GB 显存上限），这会系统性低估 PPO。
4. **单种子**：两边都只跑了一次。PPO 的 24000→25500 从 0.58 掉到 0.53 说明它自身方差就不小，单点数字要打折看。
5. **训练被硬截止截停**：21:40 deadline 触发，停在 25500（预算 25700），影响可忽略。
6. **PPO 是 mjlab 现成实现**（rsl-rl 5.5.2 PPO），不是论文作者那份 BeyondMimic PPO 的逐行复刻；超参按论文“BeyondMimic 默认”选取。

---

## 5. 为什么 PPO 这么慢（机制层面）

1. **探索是瓶颈，不是优化**：前空翻要求“跳起来 + 收腿 + 绕轴转 360°”这一组**离散发现**，PPO 的高斯探索接近随机游走，撞上它要几千迭代。
2. **奖励景观是“平台 + 悬崖”**：找到门之后，六项跟踪奖励全都只拿到上限的 7–12%（实测 TensorBoard），没有单项卡住 —— 是**同时精修六项**，难度相乘。
3. **梯度质量差**：PPO 每批 24,576 条真实样本估优势，1024 环境下方差大；SuperMimic 用可微世界模型直接对策略反传，等于每一步都拿到“干净梯度”，所以它 4100 万样本就到 0.83。
4. 这三条正是论文声称的 1000× GPU-hours 优势的来源；本实验在**单动作**上复现出 3.5× 的算力效率差 —— 单动作是 PPO 最擅长的场景，所以差距比论文的“129,514 条动作全benchmark”小得多，这是符合预期的。

---

## 6. 想要更快（超出“复现”范围）

1. **行为克隆预热**：用参考动作先监督训 actor，再 PPO 微调，通常 8 h → 1–2 h；
2. **课程学习**：先站立/半翻/落地，再拼整段；
3. **加环境数**：需要 12 GB+ 显存（8192 环境外推约 12–14 GB）；
4. **换 PPO 变体**（如非对称 critic 加特权信息、参考动作残差动作空间）。

---

## 7. 复现命令

```bash
# SuperMimic 训练（2h55m）
cd ~/supermimic_ws/supermimic && UV_NO_SYNC=1 MUJOCO_GL=egl uv run python src/supermimic/scripts/train.py \
  SuperMimic-GenCoord-G1 --motion-file ~/supermimic_ws/motions/webster.npz --num-envs 1024 \
  --runner.buffer-size 500 --runner.wm.num-batches 4 --runner.wm.batch-size 1024 \
  --runner.policy.batch-size 1024 --runner.policy.horizon 16 \
  --runner.max-iterations 40000 --runner.save-interval 500 --runner.log-interval 20 --runner.run-name webster

# PPO-Sim 训练（7h35m，1024 envs）
cd ~/supermimic_ws/mjlab_research && UV_NO_SYNC=1 MUJOCO_GL=egl uv run python \
  ~/supermimic_ws/motions/train_ppo_baseline.py --num-envs 1024 --max-iterations 25700 \
  --save-interval 500 --run-name ppo8h

# 评测（单点 / 整条曲线）
uv run python ~/supermimic_ws/motions/eval_compare.py --kind ppo --ckpt <model_x.pt> ...
uv run python ~/supermimic_ws/motions/eval_sweep.py --run-dir <run> --stride 2000 ...

# 出图 / 出视频
uv run python ~/supermimic_ws/motions/make_curve.py --ppo-curve figs/ppo_curve.json --sm-eval /tmp/sm_eval.json
uv run python ~/supermimic_ws/motions/play_ppo.py --ckpt <model_24000.pt> --out figs/ppo_best_policy.mp4
```

原始数据：`figs/ppo_curve.json`（逐 checkpoint 明细）、`figs/ppo_vs_supermimic.csv`（图里那条表）。
---

## 8. 补充：为什么肉眼看"差不多"，分数却差 0.2

同一协议（8 回合、8 环境、干净开局、无噪声）下的逐项拆解：

| 奖励项 | 权重 | SuperMimic 拿到 | PPO 拿到 | 差距 |
|---|---|---|---|---|
| root position | 0.5 | 87.4 % | 51.4 % | **−36 pt** |
| root orientation | 0.5 | 96.0 % | 86.2 % | −10 pt |
| body position | 1.0 | 96.6 % | 92.7 % | −4 pt |
| body orientation | 1.0 | 87.2 % | 68.2 % | −19 pt |
| body linear velocity | 1.0 | 81.0 % | 58.0 % | **−23 pt** |
| body angular velocity | 1.0 | 80.0 % | 56.8 % | **−23 pt** |
| action_rate_l2（罚） | −0.1 | −0.032 | −0.051 | 更抖 |
| joint_limit（罚） | −2.0 | −0.002 | −0.007 | 更贴限位 |
| **总分** | | **0.8421** | **0.6309** | |

**关键**：6 项里有 2 项是速度（线速度、角速度），合计占 40% 的权重——**视频里根本看不见**。这两项恰好是 PPO 最差的（58/57% vs 81/82%）。

再看轨迹（见 `figs/where_the_gap_is.png`）：

| | 参考 | SuperMimic | PPO |
|---|---|---|---|
| 平均根位置误差 | — | **0.134 m** | **0.442 m**（3.3×） |
| 前向位移 | 0.410 m | 0.280 m | 0.306 m |
| 空中最远点 x | 0.399 m | 0.332 m | **0.632 m（超调 0.23 m 后又被拽回来）** |
| 高度曲线 | — | 几乎重合 | 峰值低 8 cm、落地更深 |

PPO 的问题不是"翻不过去"，而是**前冲超调、躯干更歪、落地更重**；这些在 1280×720、机器人占画面 1/4 的固定机位视频里非常不显眼。

视频对照：`figs/three_way.mp4`（左 reference / 中 SuperMimic / 右 PPO，0.5× 慢放）。
