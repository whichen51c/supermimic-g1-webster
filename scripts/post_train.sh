#!/usr/bin/env bash
# Post-training pipeline: wait for the PPO baseline to finish (by itself, via the
# approved early-stop rule, or at the approved hard deadline), then
#   1. evaluate every `stride`-th checkpoint  -> figs/ppo_curve.json
#   2. render an inference video of the BEST checkpoint -> figs/ppo_best_policy.mp4
#   3. draw the SuperMimic-vs-PPO figure       -> figs/ppo_vs_supermimic.{png,pdf,csv}
#   4. optionally stitch SuperMimic | PPO side by side -> figs/side_by_side.mp4
#   5. write docs/curve_report.md
# It never starts or restarts training; it only waits for it to disappear.
# NOTE: paths below are hard-coded for this machine (WS/RUN/FIG/OUT). Edit the
#       block after `set -u` if you move the workspace or want another run.
WS="$HOME/supermimic_ws"
MJ="$WS/mjlab_research"
RUN="$(ls -d "$WS"/logs_ppo/g1_tracking/*_ppo8h 2>/dev/null | tail -1)"
FIG="$WS/figs"
OUT="$WS/docs/curve_report.md"
SM_VIDEO="$WS/motions/webster_policy_hd.mp4"
mkdir -p "$FIG"
LOG=/tmp/post_train.log

echo "[POST] $(date -Is) waiting for training to end (run=$RUN)" | tee -a "$LOG"

while pgrep -f "train_ppo_baseline.py" > /dev/null; do
  sleep 60
done
echo "[POST] $(date -Is) training ended" | tee -a "$LOG"
sleep 20

cd "$MJ" || exit 1

# 1. learning curve over checkpoints
UV_NO_SYNC=1 MUJOCO_GL=egl uv run python "$WS/motions/eval_sweep.py" \
  --run-dir "$RUN" \
  --motion-file "$WS/motions/webster.npz" \
  --stride 2000 --episodes 20 --num-envs 16 \
  --out "$FIG/ppo_curve.json" >> "$LOG" 2>&1
echo "[POST] $(date -Is) sweep exit=$?" | tee -a "$LOG"

# 2. best checkpoint -> video
BEST_CKPT="$(python3 - "$FIG/ppo_curve.json" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
if rows:
    best = max(rows, key=lambda r: r["normalized_return_mean"])
    print(best["ckpt"])
PY
)"
if [[ -n "${BEST_CKPT:-}" ]]; then
  echo "[POST] best checkpoint: $BEST_CKPT" | tee -a "$LOG"
  UV_NO_SYNC=1 MUJOCO_GL=egl uv run python "$WS/motions/play_ppo.py" \
    --ckpt "$BEST_CKPT" \
    --motion-file "$WS/motions/webster.npz" \
    --out "$FIG/ppo_best_policy.mp4" \
    --steps 200 --height 720 --width 1280 --ssaa 2 --qp 16 >> "$LOG" 2>&1
  echo "[POST] $(date -Is) video exit=$?" | tee -a "$LOG"
else
  echo "[POST] no PPO checkpoint evaluated, skipping video" | tee -a "$LOG"
fi

# 3. figure
UV_NO_SYNC=1 MUJOCO_GL=egl uv run python "$WS/motions/make_curve.py" \
  --ppo-curve "$FIG/ppo_curve.json" \
  --sm-eval /tmp/sm_eval.json \
  --out "$FIG/ppo_vs_supermimic.png" >> "$LOG" 2>&1
echo "[POST] $(date -Is) figure exit=$?" | tee -a "$LOG"

# 4. side-by-side video (SuperMimic left, PPO right) if both exist
if [[ -f "$SM_VIDEO" && -f "$FIG/ppo_best_policy.mp4" ]]; then
  ffmpeg -y -i "$SM_VIDEO" -i "$FIG/ppo_best_policy.mp4" \
    -filter_complex "[0:v]scale=640:360,setpts=PTS-STARTPTS[a];[1:v]scale=640:360,setpts=PTS-STARTPTS[b];[a][b]hstack=inputs=2[v]" \
    -map "[v]" -c:v libx264 -crf 20 -pix_fmt yuv420p -shortest \
    "$FIG/side_by_side.mp4" >> "$LOG" 2>&1
  echo "[POST] $(date -Is) side-by-side exit=$?" | tee -a "$LOG"
fi

# 5. report
{
  echo "# PPO-Sim vs SuperMimic（自动生成）"
  echo
  echo "- 生成时间：$(date -Is)"
  echo "- PPO run：\`$RUN\`"
  if [[ -f "$FIG/STOP_TRIGGERED.json" ]]; then
    echo "- 结束方式：见下（quality = 提前达标停止；deadline = 触到硬截止）"
    echo '```json'
    cat "$FIG/STOP_TRIGGERED.json"
    echo '```'
  else
    echo "- 结束方式：跑满迭代预算"
  fi
  if [[ -n "${BEST_CKPT:-}" ]]; then
    echo "- PPO 最佳 checkpoint：\`$(basename "$BEST_CKPT")\`"
  fi
  echo
  echo "## 产物"
  echo
  echo "| 文件 | 内容 |"
  echo "|---|---|"
  echo "| \`figs/ppo_vs_supermimic.png\` / \`.pdf\` | 曲线对比图 |"
  echo "| \`figs/ppo_vs_supermimic.csv\` | 曲线原始数据 |"
  echo "| \`figs/ppo_curve.json\` | 每个 checkpoint 的评测明细 |"
  echo "| \`figs/ppo_best_policy.mp4\` | 最佳 PPO checkpoint 的推理视频（1280×720，50 fps） |"
  echo "| \`figs/side_by_side.mp4\` | 左 SuperMimic / 右 PPO 同帧并排 |"
  echo
  echo "## 曲线数据"
  echo
  echo '```'
  column -s, -t "$FIG/ppo_vs_supermimic.csv" 2>/dev/null || cat "$FIG/ppo_vs_supermimic.csv"
  echo '```'
} > "$OUT"

echo "[POST] $(date -Is) done -> $OUT" | tee -a "$LOG"