#!/usr/bin/env bash
# Snapshot SuperMimic checkpoints by modification time.
#
# `supermimic_runner.py` rewrites `world_model.pt` / `actor.pt` in place every
# `save_interval` steps, so a finished run keeps only its final weights. This
# watcher copies both files into a timestamped folder whenever they change, which
# is all we need to build a *wall-clock* learning curve without touching the
# upstream code.
#
# Usage:
#   ./snapshot_ckpts.sh <run_dir> <out_dir> [poll_seconds]
# Example:
#   ./snapshot_ckpts.sh ~/supermimic_ws/supermimic/logs/SuperMimic-GenCoord-G1/2026-11-27_09-00-00 \
#                       ~/supermimic_ws/sm_snapshots 15
set -u

RUN_DIR="${1:?usage: snapshot_ckpts.sh <run_dir> <out_dir> [poll_seconds]}"
OUT_DIR="${2:?usage: snapshot_ckpts.sh <run_dir> <out_dir> [poll_seconds]}"
POLL="${3:-15}"

mkdir -p "$OUT_DIR"
last=""

while true; do
  if [[ -f "$RUN_DIR/world_model.pt" ]]; then
    cur="$(stat -c %Y "$RUN_DIR/world_model.pt")"
    if [[ "$cur" != "$last" ]]; then
      stamp="$(date +%s)"
      dest="$OUT_DIR/ckpt_$stamp"
      mkdir -p "$dest"
      cp -f "$RUN_DIR/world_model.pt" "$dest/world_model.pt" 2>/dev/null
      cp -f "$RUN_DIR/actor.pt"       "$dest/actor.pt"       2>/dev/null
      cp -f "$RUN_DIR/critic.pt"      "$dest/critic.pt"      2>/dev/null
      echo "$(date -Is) saved $dest"
      last="$cur"
    fi
  fi
  sleep "$POLL"
done