#!/usr/bin/env bash
# 后台启动 PPO 看门狗（setsid，脱离终端）。
# 所有参数原样透传给 watch_ppo.py，最常用的组合：
#   bash start_watch.sh --run-dir ~/supermimic_ws/logs_ppo/g1_tracking/<run> \
#        --motion-file ~/supermimic_ws/motions/webster.npz \
#        --interval 1800 --min-return 0.815 --max-fail 0.05 --patience 2 \
#        --hard-stop-at 21:40
set -u
WS="${WS:-$HOME/supermimic_ws}"
MJ="$WS/mjlab_research"
PY="$MJ/.venv/bin/python"

if [ "$#" -eq 0 ]; then
  echo "usage: $0 --run-dir DIR --motion-file NPZ [watch_ppo.py options]" >&2
  echo "  e.g. $0 --run-dir $WS/logs_ppo/g1_tracking/<run> --motion-file $WS/motions/webster.npz \\" >&2
  echo "            --interval 1800 --min-return 0.815 --max-fail 0.05 --patience 2 --hard-stop-at 21:40" >&2
  exit 2
fi

[ -x "$PY" ] || { echo "error: $PY not found (run: cd $MJ && uv sync --extra cu126)" >&2; exit 1; }

cd "$WS" || exit 1
# setsid: 让看门狗脱离当前 shell 的进程组，避免被 pkill/关终端带走
exec setsid "$PY" "$WS/motions/watch_ppo.py" "$@"