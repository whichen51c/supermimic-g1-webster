#!/usr/bin/env python3
"""Draw the SuperMimic vs PPO-Sim learning-curve comparison.

Inputs
  --ppo-curve   json from eval_sweep.py
  --sm-eval     json from eval_compare.py --kind supermimic (final policy only)
Outputs
  png + pdf next to --out, plus a small CSV table.

Top panel: normalized return vs wall-clock.  The SuperMimic policy is a
horizontal reference level with a marker at its own training budget (2 h 55 m);
the dotted vertical line puts that same budget on the PPO curve, so the figure
reads "where PPO got in the time SuperMimic needed".
Bottom panel: failure rate and episode length, i.e. *how* the score is earned.
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SM_TRAIN_HOURS = (2 * 3600 + 55 * 60) / 3600.0  # 2h55m, measured on this machine
C_SM = "#1f77b4"
C_PPO = "#d62728"


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--ppo-curve", required=True)
  p.add_argument("--sm-eval", required=True)
  p.add_argument("--out", default="~/supermimic_ws/figs/ppo_vs_supermimic.png")
  args = p.parse_args()

  ppo = json.loads(open(os.path.expanduser(args.ppo_curve)).read())
  sm = json.loads(open(os.path.expanduser(args.sm_eval)).read())

  t = np.array([r["wall_s"] for r in ppo]) / 3600.0
  y = np.array([r["normalized_return_mean"] for r in ppo])
  ye = np.array([r["normalized_return_std"] for r in ppo])
  it = np.array([r["iteration"] for r in ppo])
  fail = np.array([r["failure_rate"] for r in ppo])
  elen = np.array([r["episode_len_mean"] for r in ppo])

  sm_y = sm["normalized_return_mean"]
  sm_e = sm["normalized_return_std"]

  fig, (ax, ax2) = plt.subplots(
    2, 1, figsize=(9.4, 7.4), dpi=200, sharex=True,
    gridspec_kw=dict(height_ratios=[3.0, 1.15], hspace=0.12),
  )

  # ---------- top: normalized return ----------
  ax.axhline(sm_y, color=C_SM, ls="--", lw=1.6,
             label=f"SuperMimic final: {sm_y:.3f} ± {sm_e:.3f} "
                   f"(failure {sm['failure_rate']:.0%}, {SM_TRAIN_HOURS:.2f} h)")
  ax.errorbar([SM_TRAIN_HOURS], [sm_y], yerr=[sm_e], fmt="o", ms=7, color=C_SM,
              capsize=4, zorder=5)

  ax.plot(t, y, "-o", ms=4, lw=1.8, color=C_PPO,
          label="PPO-Sim (1024 envs, 29-DoF tracking)")
  ax.fill_between(t, y - ye, y + ye, color=C_PPO, alpha=0.15, lw=0)

  ax.axvline(SM_TRAIN_HOURS, color="0.45", ls=":", lw=1.3)
  ax.annotate(f"SuperMimic budget\n{SM_TRAIN_HOURS:.2f} h",
              xy=(SM_TRAIN_HOURS, 1.0), xytext=(SM_TRAIN_HOURS - 0.55, 0.90),
              fontsize=8.5, color="0.35", ha="center", va="top")

  # where PPO was when SuperMimic finished
  k = int(np.searchsorted(t, SM_TRAIN_HOURS, side="right") - 1)
  if k >= 0:
    ax.plot([SM_TRAIN_HOURS], [y[k]], marker="*", ms=15, color=C_PPO, zorder=6)
    ax.annotate(f"PPO @ {SM_TRAIN_HOURS:.2f} h: {y[k]:.3f}\n"
                f"(iter {it[k] // 1000}k, fail {fail[k]:.0%})",
                xy=(SM_TRAIN_HOURS, y[k]),
                xytext=(SM_TRAIN_HOURS + 0.75, y[k] - 0.22),
                fontsize=8.5, color=C_PPO,
                arrowprops=dict(arrowstyle="->", color=C_PPO, lw=0.9))

  # PPO's own best point
  b = int(np.argmax(y))
  ax.plot([t[b]], [y[b]], marker="o", ms=9, mfc="none", mec=C_PPO, mew=2, zorder=6)
  ax.annotate(f"PPO best: {y[b]:.3f} @ {t[b]:.2f} h",
              xy=(t[b], y[b]), xytext=(t[b] - 2.55, y[b] + 0.10),
              fontsize=8.5, color=C_PPO,
              arrowprops=dict(arrowstyle="->", color=C_PPO, lw=0.9))

  ax.set_ylabel("normalized return  (episode return / max possible)")
  ax.set_ylim(-0.02, 1.05)
  ax.set_title(
    "SuperMimic vs PPO-Sim on one 29-DoF G1 Webster flip\n"
    "same motion, reward, terminations, 1024 envs; single RTX 4050 Laptop (6 GB)",
    fontsize=11,
  )
  ax.grid(alpha=0.3)
  ax.legend(loc="lower right", fontsize=9, framealpha=0.95)

  # ---------- bottom: failure rate & episode length ----------
  ax2.plot(t, fail * 100, "-o", ms=3.5, lw=1.5, color="#ff7f0e",
           label="failure rate (%)")
  ax2.set_ylabel("failure rate (%)", color="#ff7f0e")
  ax2.tick_params(axis="y", labelcolor="#ff7f0e")
  ax2.set_ylim(-3, 105)
  ax2.grid(alpha=0.3)

  ax2b = ax2.twinx()
  ax2b.plot(t, elen, "-s", ms=3, lw=1.2, color="0.35", alpha=0.85,
            label="episode length (steps)")
  ax2b.axhline(130, color=C_SM, ls="--", lw=1.0, alpha=0.7)
  ax2b.set_ylabel("episode length (steps, max 130)", color="0.35")
  ax2b.tick_params(axis="y", labelcolor="0.35")
  ax2b.set_ylim(0, 145)
  ax2b.annotate("clip length 130", xy=(t.max(), 130), xytext=(t.max() * 0.55, 133),
                fontsize=8, color=C_SM, ha="left", va="bottom")

  ax2.set_xlabel("wall-clock training time (h)")
  ax2.set_xlim(0, max(t.max(), SM_TRAIN_HOURS) * 1.05)
  lines = ax2.get_lines() + ax2b.get_lines()[:1]
  ax2.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=8.5)

  out = os.path.expanduser(args.out)
  os.makedirs(os.path.dirname(out), exist_ok=True)
  fig.savefig(out, bbox_inches="tight")
  fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
  print(f"[INFO] wrote {out}")

  csv = out.replace(".png", ".csv")
  with open(csv, "w") as fh:
    fh.write("method,iteration,wall_hours,normalized_return,std,failure_rate,episode_len\n")
    for r in ppo:
      fh.write(f"ppo,{r['iteration']},{r['wall_s'] / 3600:.3f},"
               f"{r['normalized_return_mean']:.4f},{r['normalized_return_std']:.4f},"
               f"{r['failure_rate']:.2f},{r['episode_len_mean']:.1f}\n")
    fh.write(f"supermimic,-1,{SM_TRAIN_HOURS:.3f},{sm_y:.4f},{sm_e:.4f},"
             f"{sm['failure_rate']:.2f},{sm['episode_len_mean']:.1f}\n")
  print(f"[INFO] wrote {csv}")


if __name__ == "__main__":
  main()