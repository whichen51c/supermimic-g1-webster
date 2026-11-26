#!/usr/bin/env bash
set -u
WS="$HOME/supermimic_ws"
RUN="$(ls -d "$WS"/logs_ppo/g1_tracking/*_ppo8h | tail -1)"
cd "$WS" || exit 1
exec setsid "$WS/mjlab_research/.venv/bin/python" "$WS/motions/watch_ppo.py" \
  --run-dir "$RUN" --motion-file "$WS/motions/webster.npz" \
  --interval 1800 --num-envs 8 --episodes 20 \
  --min-return 0.815 --max-fail 0.05 --patience 2 --hard-stop-at 21:40
