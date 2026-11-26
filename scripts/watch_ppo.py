"""Watch a running PPO baseline, evaluate its newest checkpoint periodically, and
stop the training only when either

  * the approved quality rule fires (return >= min-return and failure <= max-fail
    for `patience` consecutive evaluations), or
  * the hard wall-clock deadline passes (training must be over by then).

It never starts training, never restarts it, and never touches its config. The
only thing it can do to the trainer is send SIGTERM when one of the two rules
above is met; both rules were explicitly requested by the user.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import datetime

EVAL = Path.home() / "supermimic_ws" / "motions" / "eval_compare.py"
RESULT_RE = re.compile(
    r"\[RESULT\]\s+\w+:\s+norm_return=([-\d.]+)\s+\+-([\d.]+)\s+failure=([\d.]+)\s+len=([\d.]+)"
)


def newest_ckpt(run_dir: Path):
  best = None
  for f in run_dir.glob("model_*.pt"):
    m = re.fullmatch(r"model_(\d+)\.pt", f.name)
    if m and (best is None or int(m.group(1)) > best[0]):
      best = (int(m.group(1)), f)
  return best


def train_pids():
  try:
    out = subprocess.run(["pgrep", "-f", "train_ppo_baseline.py"],
                         capture_output=True, text=True).stdout
    return [int(x) for x in out.split() if x.strip().isdigit()]
  except Exception:
    return []


def parse_deadline(text):
  """Accept 'HH:MM', 'HH:MM:SS' (today, local time) or a full ISO timestamp."""
  if not text:
    return None
  if "T" in text:
    return datetime.datetime.fromisoformat(text).timestamp()
  parts = [int(x) for x in text.split(":")]
  now = datetime.datetime.now()
  hh, mm = parts[0], parts[1]
  ss = parts[2] if len(parts) > 2 else 0
  when = now.replace(hour=hh, minute=mm, second=ss, microsecond=0)
  if when <= now:  # a deadline in the past today already passed
    return when.timestamp()
  return when.timestamp()


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--run-dir", required=True)
  p.add_argument("--motion-file", required=True)
  p.add_argument("--interval", type=float, default=1800.0, help="seconds between evaluations")
  p.add_argument("--num-envs", type=int, default=8, help="eval batch size (kept small: shares the GPU)")
  p.add_argument("--episodes", type=int, default=20)
  p.add_argument("--min-return", type=float, default=0.815)
  p.add_argument("--max-fail", type=float, default=0.05)
  p.add_argument("--patience", type=int, default=2)
  p.add_argument("--hard-stop-at", default=None,
                 help="wall-clock deadline, e.g. 21:40 (training is SIGTERMed by then)")
  p.add_argument("--out", default=str(Path.home() / "supermimic_ws" / "figs" / "ppo_watch.jsonl"))
  p.add_argument("--flag", default=str(Path.home() / "supermimic_ws" / "figs" / "STOP_TRIGGERED.json"))
  args = p.parse_args()

  run_dir = Path(os.path.expanduser(args.run_dir))
  out = Path(os.path.expanduser(args.out))
  out.parent.mkdir(parents=True, exist_ok=True)
  flag = Path(os.path.expanduser(args.flag))
  if flag.exists():
    flag.unlink()

  deadline = parse_deadline(args.hard_stop_at)

  env = dict(os.environ, UV_NO_SYNC="1", MUJOCO_GL="egl", CUDA_VISIBLE_DEVICES="0")
  evaluated = set()
  streak = 0
  tmp = Path("/tmp/_watch_eval.json")

  print(f"[WATCH] run_dir={run_dir} interval={args.interval:.0f}s "
        f"rule: return>={args.min_return} and fail<={args.max_fail} x{args.patience} "
        f"deadline={datetime.datetime.fromtimestamp(deadline) if deadline else None}",
        flush=True)

  def stop(reason, it, rec, extra=None):
    killed = []
    for pid in train_pids():
      try:
        os.kill(pid, signal.SIGTERM)
        killed.append(pid)
      except ProcessLookupError:
        pass
    payload = {"reason": reason, "stopped_at_iteration": it, "evaluation": rec,
               "killed_pids": killed, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if extra:
      payload.update(extra)
    flag.write_text(json.dumps(payload, indent=2))
    print(f"[WATCH] STOP ({reason}) -> training {killed}; flag={flag}", flush=True)

  next_eval = time.time() + args.interval
  while True:
    now = time.time()
    pids = train_pids()

    if not pids:
      print("[WATCH] training finished, nothing to stop, exiting", flush=True)
      return

    if deadline is not None and now >= deadline:
      ck = newest_ckpt(run_dir)
      stop("deadline", ck[0] if ck else None, None,
           extra={"deadline": datetime.datetime.fromtimestamp(deadline).isoformat()})
      return

    if now >= next_eval:
      next_eval = now + args.interval
      ck = newest_ckpt(run_dir)
      if ck is None:
        print("[WATCH] no checkpoint yet", flush=True)
      else:
        it, f = ck
        if it in evaluated:
          print(f"[WATCH] iter {it} already evaluated", flush=True)
        else:
          cmd = [sys.executable, str(EVAL), "--kind", "ppo", "--ckpt", str(f),
                 "--motion-file", args.motion_file, "--episodes", str(args.episodes),
                 "--num-envs", str(args.num_envs), "--out", str(tmp)]
          print(f"[WATCH] evaluating iter={it} ...", flush=True)
          r = subprocess.run(cmd, capture_output=True, text=True, env=env)
          m = RESULT_RE.search(r.stdout or "")
          if not m:
            print(f"[WATCH] eval failed iter={it}: {(r.stderr or '')[-400:]}", flush=True)
          else:
            ret, std, fail, length = map(float, m.groups())
            evaluated.add(it)
            rec = {"iteration": it, "wall": time.time(), "norm_return": ret, "std": std,
                   "failure": fail, "len": length}
            with out.open("a") as fh:
              fh.write(json.dumps(rec) + "\n")
            hit = ret >= args.min_return and fail <= args.max_fail
            streak = streak + 1 if hit else 0
            print(f"[WATCH] iter={it} ret={ret:.4f} fail={fail:.2f} len={length:.0f} "
                  f"hit={hit} streak={streak}/{args.patience}", flush=True)
            if streak >= args.patience:
              stop("quality", it, rec)
              return

    time.sleep(min(30.0, max(5.0, args.interval / 10.0)))


if __name__ == "__main__":
  main()