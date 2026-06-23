from . import BaseController
import numpy as np
import osqp
from scipy import sparse

# Receding-horizon MPC for the tinyphysics lateral dynamics.
#
# Plant model (DC-calibrated from the step-response probe; gain 2.0, roll 0.748):
#   lat_{t+1} = A*lat + B*action + C*roll + D
A, B, C, D = 0.9, 0.2, 0.0748, 0.0065

HORIZON = 30        # preview horizon (future_plan provides 50)
W_ERR = 1.0         # tracking weight
W_JERK = 2.0        # jerk weight (true cost ratio jerk:err = 2:1)
R_DU = 5.0          # control-rate penalty (smoothness + conditioning)
R_U = 0.5           # control-magnitude penalty (conditioning; keeps QP well-posed)
DMAX = 0.25         # hard slew-rate limit on action per step (anti-bang-bang)
BETA_DIST = 0.0     # disturbance-in-prediction gain (fragile; prefer KI_EXT)
KI_EXT = 0.05       # external integral on action (robust offset-free tracking)
I_CLAMP = 5.0       # anti-windup bound on the external integral


class Controller(BaseController):
  """
  Constrained receding-horizon MPC. Each step it solves a condensed QP over the
  preview horizon that minimizes the challenge's true cost (tracking + jerk),
  subject to action box limits and a slew-rate limit (which prevent the
  ill-conditioned unconstrained solution from going bang-bang). An online
  disturbance estimate adds offset-free (integral) tracking.
  """

  def __init__(self):
    H = HORIZON
    self.H = H
    self.Apow = A ** np.arange(H + 1)            # [A^0 .. A^H]

    # Condensed prediction: L = f + G u, with G[k,j] = B*A^(k-j) for j<=k
    G = np.zeros((H, H))
    for k in range(H):
      G[k, :k + 1] = B * self.Apow[:k + 1][::-1]
    D1 = np.eye(H) - np.eye(H, k=-1)             # first-difference (jerk) operator
    S = np.eye(H) - np.eye(H, k=-1)              # control-rate operator
    self.G, self.GT = G, G.T
    self.D1 = D1
    self.DG, self.DGT = D1 @ G, (D1 @ G).T
    self.S, self.ST = S, S.T

    M = (W_ERR * (G.T @ G) + W_JERK * (self.DG.T @ self.DG)
         + R_DU * (S.T @ S) + R_U * np.eye(H))
    P = sparse.csc_matrix(2.0 * M)
    Ac = sparse.vstack([sparse.eye(H), sparse.csc_matrix(S)]).tocsc()  # [box; rate]

    self.prob = osqp.OSQP()
    self.prob.setup(P=P, q=np.zeros(H), A=Ac,
                    l=np.concatenate([-2 * np.ones(H), -DMAX * np.ones(H)]),
                    u=np.concatenate([2 * np.ones(H), DMAX * np.ones(H)]),
                    verbose=False, warm_start=True,
                    eps_abs=1e-4, eps_rel=1e-4, max_iter=4000)

    self.prev_action = 0.0
    self.prev_feat = None       # (lat, action, roll) used for last prediction
    self.dist = 0.0             # disturbance-in-prediction estimate
    self.integ = 0.0            # external integral of tracking error

  def _estimate_disturbance(self, current_lataccel):
    if self.prev_feat is None:
      return
    lat, act, roll = self.prev_feat
    pred = A * lat + B * act + C * roll + D + self.dist
    self.dist += BETA_DIST * (current_lataccel - pred)

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    self._estimate_disturbance(current_lataccel)
    H = self.H

    # preview targets/roll for steps k=1..H, padded by holding the last value
    plan = list(future_plan.lataccel) or [target_lataccel]
    rollp = list(future_plan.roll_lataccel) or [state.roll_lataccel]
    tgt = np.array((plan + [plan[-1]] * H)[:H])
    roll = np.array((rollp + [rollp[-1]] * H)[:H])

    # free response f (no control): f[k] = A^(k+1)*lat_0 + sum_{j<=k} A^(k-j)*drive_j
    # drive includes the disturbance estimate held constant -> integral action
    drive = C * roll + D + self.dist
    f = self.Apow[1:] * current_lataccel
    for k in range(H):
      f[k] += np.dot(self.Apow[:k + 1][::-1], drive[:k + 1])

    c1 = np.zeros(H); c1[0] = -current_lataccel        # jerk offset (lat_1 - lat_0)
    s0 = np.zeros(H); s0[0] = -self.prev_action        # rate offset (u_0 - u_prev)
    q = 2.0 * (W_ERR * self.GT @ (f - tgt)
               + W_JERK * self.DGT @ (self.D1 @ f + c1)
               + R_DU * self.ST @ s0)

    # bounds: box [-2,2] on u; slew |u_k - u_{k-1}| <= DMAX (first row vs u_prev)
    rate_l = np.full(H, -DMAX); rate_l[0] = self.prev_action - DMAX
    rate_u = np.full(H, DMAX); rate_u[0] = self.prev_action + DMAX
    self.prob.update(q=q,
                     l=np.concatenate([-2 * np.ones(H), rate_l]),
                     u=np.concatenate([2 * np.ones(H), rate_u]))
    res = self.prob.solve()

    # external integral action (robust offset-free correction, outside the QP)
    self.integ = float(np.clip(self.integ + (target_lataccel - current_lataccel), -I_CLAMP, I_CLAMP))

    if res.x is None or not np.isfinite(res.x[0]):
      action = self.prev_action
    else:
      action = float(np.clip(res.x[0] + KI_EXT * self.integ, -2.0, 2.0))

    self.prev_action = action
    self.prev_feat = (current_lataccel, action, state.roll_lataccel)
    return action
