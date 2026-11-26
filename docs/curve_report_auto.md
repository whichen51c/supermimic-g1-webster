# PPO-Sim vs SuperMimic（自动生成）

- 生成时间：2026-11-26T21:45:57+08:00
- PPO run：`/home/vc/supermimic_ws/logs_ppo/g1_tracking/2026-11-26_14-05-36_ppo8h`
- 结束方式：见下（quality = 提前达标停止；deadline = 触到硬截止）
```json
{
  "reason": "deadline",
  "stopped_at_iteration": 25500,
  "evaluation": null,
  "killed_pids": [
    16677,
    16684,
    16687
  ],
  "time": "2026-11-26T21:40:08",
  "deadline": "2026-11-26T21:40:00"
}```
- PPO 最佳 checkpoint：`model_24000.pt`

## 产物

| 文件 | 内容 |
|---|---|
| `figs/ppo_vs_supermimic.png` / `.pdf` | 曲线对比图 |
| `figs/ppo_vs_supermimic.csv` | 曲线原始数据 |
| `figs/ppo_curve.json` | 每个 checkpoint 的评测明细 |
| `figs/ppo_best_policy.mp4` | 最佳 PPO checkpoint 的推理视频（1280×720，50 fps） |
| `figs/side_by_side.mp4` | 左 SuperMimic / 右 PPO 同帧并排 |

## 曲线数据

```
method      iteration  wall_hours  normalized_return  std     failure_rate  episode_len
ppo         0          0.000       0.0471             0.0048  1.00          18.2
ppo         2000       0.592       0.0182             0.0027  1.00          10.7
ppo         4000       1.167       0.0383             0.0193  1.00          38.1
ppo         6000       1.689       0.1482             0.1542  0.80          72.3
ppo         8000       2.211       0.2890             0.1894  0.35          102.8
ppo         10000      2.731       0.3350             0.2185  0.35          101.9
ppo         12000      3.249       0.4039             0.2203  0.25          107.5
ppo         14000      3.767       0.5254             0.1988  0.15          112.7
ppo         16000      4.330       0.4074             0.2406  0.30          99.5
ppo         18000      4.992       0.4561             0.2065  0.20          107.8
ppo         20000      5.662       0.5092             0.1768  0.15          121.7
ppo         22000      6.369       0.5466             0.2079  0.15          114.2
ppo         24000      7.029       0.5802             0.1398  0.05          125.2
ppo         25500      7.509       0.5309             0.2199  0.20          113.0
supermimic  -1         2.917       0.8345             0.0125  0.00          129.0
```
