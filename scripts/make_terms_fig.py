"""Figure: where the 0.84 vs 0.63 gap actually lives.

Panel A  per-term percentage of its ceiling (SuperMimic vs PPO)
Panel B  base forward position vs time (reference / SuperMimic / PPO)
Panel C  base height vs time
Panel D  side-view path (x-z)

Usage:
  UV_NO_SYNC=1 uv run python ~/supermimic_ws/motions/make_terms_fig.py \
      --sm-terms /tmp/sm_terms.json --ppo-terms /tmp/ppo_terms.json \
      --sm-trace /tmp/trace_sm.npz --ppo-trace /tmp/trace_ppo.npz \
      --out ~/supermimic_ws/figs/where_the_gap_is.png
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C_SM, C_PPO, C_REF = "#1f77b4", "#d62728", "0.25"

PRETTY = {
  "motion_global_root_pos": "root position",
  "motion_global_root_ori": "root orientation",
  "motion_body_pos": "body position",
  "motion_body_ori": "body orientation",
  "motion_body_lin_vel": "body linear vel",
  "motion_body_ang_vel": "body angular vel",
}


def fracs(d):
  return {k: 100.0 * d["term_contrib"][k] / d["term_max_contrib"][k]
          for k in d["term_contrib"] if d["term_max_contrib"][k] > 1e-9
          and d["term_contrib"][k] > 0}


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--sm-terms", required=True)
  p.add_argument("--ppo-terms", required=True)
  p.add_argument("--sm-trace", required=True)
  p.add_argument("--ppo-trace", required=True)
  p.add_argument("--out", default="~/supermimic_ws/figs/where_the_gap_is.png")
  args = p.parse_args()

  sm = json.load(open(os.path.expanduser(args.sm_terms)))
  pp = json.load(open(os.path.expanduser(args.ppo_terms)))
  fs, fp = fracs(sm), fracs(pp)
  keys = [k for k in PRETTY if k in fs and k in fp] or sorted(fs)

  ts = np.load(os.path.expanduser(args.sm_trace))
  tp = np.load(os.path.expanduser(args.ppo_trace))

  fig = plt.figure(figsize=(12.6, 7.6), dpi=200)
  gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.24)

  # ---- A: per-term ceiling achieved ----
  ax = fig.add_subplot(gs[0, 0])
  y = np.arange(len(keys))
  ax.barh(y - 0.19, [fs[k] for k in keys], height=0.36, color=C_SM, label="SuperMimic")
  ax.barh(y + 0.19, [fp[k] for k in keys], height=0.36, color=C_PPO, label="PPO-Sim")
  for i, k in enumerate(keys):
    ax.text(fs[k] + 1.2, i - 0.19, f"{fs[k]:.0f}%", va="center", fontsize=8, color=C_SM)
    ax.text(fp[k] + 1.2, i + 0.19, f"{fp[k]:.0f}%", va="center", fontsize=8, color=C_PPO)
  ax.set_yticks(y, [PRETTY[k] for k in keys])
  ax.invert_yaxis()
  ax.set_xlim(0, 112)
  ax.set_xlabel("share of that term's ceiling (%)")
  ax.set_title("A.  Six reward terms, same episode protocol", fontsize=10, loc="left")
  ax.legend(loc="lower right", fontsize=8.5)
  ax.grid(axis="x", alpha=0.3)

  # ---- B: forward position ----
  ax = fig.add_subplot(gs[0, 1])
  t = ts["t"]
  ax.plot(t, ts["ref_x"], "--", color=C_REF, lw=1.6, label="reference motion")
  ax.plot(t, ts["x"], color=C_SM, lw=1.8, label="SuperMimic")
  ax.plot(t, tp["x"], color=C_PPO, lw=1.8, label="PPO-Sim")
  ax.set_xlabel("time (s)")
  ax.set_ylabel("base forward position x (m)")
  ax.set_title("B.  Where it lands: forward travel", fontsize=10, loc="left")
  ax.grid(alpha=0.3)
  ax.legend(fontsize=8.5, loc="upper left")

  # ---- C: height ----
  ax = fig.add_subplot(gs[1, 0])
  ax.plot(t, ts["ref_z"], "--", color=C_REF, lw=1.6, label="reference motion")
  ax.plot(t, ts["z"], color=C_SM, lw=1.8, label="SuperMimic")
  ax.plot(t, tp["z"], color=C_PPO, lw=1.8, label="PPO-Sim")
  ax.set_xlabel("time (s)")
  ax.set_ylabel("base height z (m)")
  ax.set_title("C.  Jump height profile", fontsize=10, loc="left")
  ax.grid(alpha=0.3)
  ax.legend(fontsize=8.5)

  # ---- D: side view path ----
  ax = fig.add_subplot(gs[1, 1])
  ax.plot(ts["ref_x"], ts["ref_z"], "--", color=C_REF, lw=1.6, label="reference motion")
  ax.plot(ts["x"], ts["z"], color=C_SM, lw=1.8, label="SuperMimic")
  ax.plot(tp["x"], tp["z"], color=C_PPO, lw=1.8, label="PPO-Sim")
  ax.set_xlabel("x (m)")
  ax.set_ylabel("z (m)")
  ax.set_title("D.  Side view of the same rollouts", fontsize=10, loc="left")
  ax.grid(alpha=0.3)
  ax.legend(fontsize=8.5, loc="upper left")

  fig.suptitle("SuperMimic 0.842 vs PPO-Sim 0.631 — where the gap actually is",
               fontsize=12.5, y=0.985)

  out = os.path.expanduser(args.out)
  os.makedirs(os.path.dirname(out), exist_ok=True)
  fig.savefig(out, bbox_inches="tight")
  fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
  print(f"[INFO] wrote {out}")


if __name__ == "__main__":
  main()