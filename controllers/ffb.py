from . import BaseController
import numpy as np

# 2-DOF control: steady-state model-inverse feedforward (anticipates the slow
# plant via a smoothed look-ahead target) + PID feedback (integral = offset-free).
#
# Feedforward is parametrized by interpretable DC gains, calibrated from a
# constant-action step-response probe of the real model (more reliable than the
# autocorrelation-biased regression):
#   action -> lataccel DC gain  ~ 2.0   (action 0.5 -> lat ~1.0, action 1.0 -> ~2.0)
#   roll   -> lataccel DC gain  ~ 0.748
G_DC = 2.0      # action->lataccel steady-state gain
G_ROLL = 0.748  # roll->lataccel steady-state gain (subtracted out by FF)
BIAS = 0.065    # steady-state offset

FF = 1.0        # feedforward scale
KP = 0.10       # proportional
KI = 0.10       # integral (offset-free tracking)
KD = 0.0        # derivative (adds jerk; keep small/zero)
LEAD = 5        # look-ahead steps for the feedforward target (compensates lag)
SMOOTH = 3      # averaging window on the look-ahead target (reduces jerk)
I_CLAMP = 5.0   # anti-windup bound on the integral term


class Controller(BaseController):
  """
  Model-based feedforward + PID for the tinyphysics lateral dynamics.

  Feedforward inverts the plant's steady-state DC gain on a smoothed, look-ahead
  target so the slow plant is driven early enough to track turns without lag and
  without amplifying target noise. PID feedback (integral = offset-free) corrects
  residual model mismatch and road-roll disturbance.
  """

  def __init__(self):
    self.i = 0.0
    self.prev_err = 0.0

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    plan = future_plan.lataccel
    # smoothed look-ahead target to compensate the plant's lag
    if len(plan) >= LEAD + SMOOTH:
      tgt_ahead = float(np.mean(plan[LEAD:LEAD + SMOOTH]))
    elif len(plan):
      tgt_ahead = float(np.mean(plan))
    else:
      tgt_ahead = target_lataccel

    # steady-state feedforward via calibrated DC gains
    u_ff = (tgt_ahead - G_ROLL * state.roll_lataccel - BIAS) / G_DC

    # PID feedback on the current tracking error
    err = target_lataccel - current_lataccel
    self.i = float(np.clip(self.i + err, -I_CLAMP, I_CLAMP))
    d = err - self.prev_err
    self.prev_err = err
    u_fb = KP * err + KI * self.i + KD * d

    return float(np.clip(FF * u_ff + u_fb, -2.0, 2.0))
