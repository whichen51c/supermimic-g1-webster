#!/usr/bin/env python3
"""Evaluate a series of PPO checkpoints and record the learning curve.

Each checkpoint is scored in a *separate* subprocess so the GPU is released
between runs (a 6 GB card cannot hold the evaluator and its own leftovers).
Wall-clock time for a checkpoint is taken from the file's mtime, which is when
the runner wrote it, i.e. exactly when that policy existed.

Output: a JSON list of {iteration, wall_s, normalized_return, std, failure_rate,
episode_len} that `make_curve.py` turns into the comparison figure.

Usage (from ~/supermimic_ws/mjlab_research):
  UV_NO_SYNC=1 MUJOCO_GL=egl uv run python ~/supermimic_ws/motions/eval_sweep.py \
      --run-dir ~/supermimic_ws/logs_ppo/g1_tracking/<ts>_ppo8h \
      --motion-file ~/supermimic_ws/motions/webster.npz \
      --stride 2000 --episodes 20 --out ~/supermimic_ws/figs/ppo_curve.json
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

EVAL = Path(__file__).with_name("eval_compare.py")


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--run-dir", required=True)
  p.add_argument("--motion-file", required=True)
  p.add_argument("--stride", type=int, default=2000, help="iterations between evaluated checkpoints")
  p.add_argument("--episodes", type=int, default=20)
  p.add_argument("--num-envs", type=int, default=16)
  p.add_argument("--out", required=True)
  p.add_argument("--python", default=sys.executable)
  args = p.parse_args()

  run_dir = Path(os.path.expanduser(args.run_dir))
  ckpts = []
  for f in run_dir.glob("model_*.pt"):
    m = re.fullmatch(r"model_(\d+)\.pt", f.name)
    if m:
      ckpts.append((int(m.group(1)), f))
  ckpts.sort()
  if not ckpts:
    raise SystemExit(f"no model_*.pt in {run_dir}")

  # Keep the last checkpoint plus every `stride`-th one (and iteration 0).
  keep = [c for i, c in enumerate(ckpts) if c[0] % args.stride == 0 or i == len(ckpts) - 1]
  t0 = min(f.stat().st_mtime for _, f in keep)
  print(f"[INFO] {len(keep)}/{len(ckpts)} checkpoints, t0={t0}")

  rows = []
  tmp = Path("/tmp/_sweep_eval.json")
  for it, f in keep:
    cmd = [
      args.python, str(EVAL),
      "--kind", "ppo", "--ckpt", str(f),
      "--motion-file", args.motion_file,
      "--episodes", str(args.episodes), "--num-envs", str(args.num_envs),
      "--out", str(tmp),
    ]
    env = dict(os.environ, UV_NO_SYNC="1", MUJOCO_GL="egl")
    print(f"[INFO] eval iter={it} ...", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0 or not tmp.exists():
      print(f"[WARN] iter={it} failed:\n{r.stderr[-800:]}")
      continue
    d = json.loads(tmp.read_text())
    d.update(iteration=it, wall_s=f.stat().st_mtime - t0, ckpt=str(f))
    rows.append(d)
    tmp.unlink()
    print(f"[INFO] iter={it} norm={d['normalized_return_mean']:.4f} "
          f"fail={d['failure_rate']:.2f} len={d['episode_len_mean']:.0f} "
          f"t={d['wall_s'] / 3600:.2f}h", flush=True)

  Path(os.path.expanduser(args.out)).parent.mkdir(parents=True, exist_ok=True)
  Path(os.path.expanduser(args.out)).write_text(json.dumps(rows, indent=2))
  print(f"[INFO] wrote {args.out} ({len(rows)} points)")


if __name__ == "__main__":
  main()