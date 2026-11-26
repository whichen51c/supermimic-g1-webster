"""Env-side edits that make the stock mjlab tracking task match SuperMimic.

SuperMimic does not use the stock task: `supermimic/src/supermimic/tasks/
env_cfgs.py::gencoord_env_cfg` derives from `unitree_g1_flat_tracking_env_cfg`
and then changes the environment itself. For a fair PPO comparison the baseline
must inherit exactly those changes, otherwise the two methods would be trained
and scored on two different tasks (different anchor body, different termination
set, different randomization, different observations, different reward weights).

Sources of each line are noted so the mapping can be re-checked when the task
definition changes upstream.
"""


def apply_supermimic_env_patch(cfg) -> None:
  """Patch a loaded mjlab tracking env cfg in place (see gencoord_env_cfg)."""
  # rewards: self-collision term removed, joint-limit penalty -10 -> -2
  # (supermimic/.../tasks/env_cfgs.py:192-194)
  cfg.rewards.pop("self_collisions", None)
  cfg.rewards["joint_limit"].weight = -2.0

  # anchor body: base task tracks the torso_link, SuperMimic the pelvis
  # (supermimic/.../tasks/env_cfgs.py:164)
  cfg.commands["motion"].anchor_body_name = "pelvis"

  # terminations: SuperMimic drops the end-effector position check
  # (supermimic/.../tasks/env_cfgs.py:199)
  cfg.terminations.pop("ee_body_pos", None)

  # randomization: keep foot friction / CoM / encoder bias, drop push_robot
  # (supermimic/.../tasks/env_cfgs.py:186-190)
  cfg.events = {
    name: term
    for name, term in cfg.events.items()
    if name in {"foot_friction", "base_com", "encoder_bias"}
  }

  # observations: SuperMimic's actor is sensor-only (no base linear velocity)
  # (supermimic/.../tasks/env_cfgs.py:126-143)
  cfg.observations["actor"].terms.pop("base_lin_vel", None)