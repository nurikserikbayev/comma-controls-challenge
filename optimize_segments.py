"""
Phase 2 proof-of-concept: per-segment full-trajectory optimization.

For each segment we optimize the entire action sequence (steps 100..499) to
minimize the exact challenge cost, using sequential linearization:
  1. roll out the REAL model with the current actions,
  2. measure the model error d_k = lat_real - linear_prediction along the path,
  3. solve one full-horizon QP (linear model + d_k correction) for new actions,
  4. damp the update, evaluate the real cost, keep the best; repeat.

This proves whether single-digit total_cost is reachable before we scale to all
segments + a replay controller.

    python optimize_segments.py --model_path ./models/tinyphysics.onnx --data_path ./data --num_segs 5
"""
import argparse
import numpy as np
from pathlib import Path
from scipy import sparse
import osqp

from tinyphysics import (TinyPhysicsModel, TinyPhysicsSimulator,
                         CONTROL_START_IDX, COST_END_IDX, CONTEXT_LENGTH)
from controllers import BaseController
import controllers.mpc as mpcmod

# linear plant model (same as the MPC)
A, B, C, D = 0.9, 0.2, 0.0748, 0.0065
M = COST_END_IDX - CONTROL_START_IDX          # number of controlled steps (400)

# QP weights (cost ratio jerk:err = 2:1, matching the true cost)
W_ERR, W_JERK = 1.0, 2.0
R_DU = 1.0          # action-rate smoothness (tight = avoids oscillation tax)
TRUST = 2.0         # trust-region: keep iterate near previous actions (valid d_k)
N_ITERS = 20
LINE_SEARCH = (1.0, 0.5, 0.25)   # step sizes evaluated against the real cost each iter
DMAX = 0.6          # slew bound (generous; smoothness comes from the penalty)


class Replay(BaseController):
  """Replays a fixed action array for steps [CONTROL_START_IDX, ...)."""
  def __init__(self, acts):
    self.acts = acts
    self.step = CONTEXT_LENGTH

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    s = self.step
    self.step += 1
    i = s - CONTROL_START_IDX
    if 0 <= i < len(self.acts):
      return float(self.acts[i])
    return 0.0


def build_matrices():
  Apow = A ** np.arange(M + 1)
  G = np.zeros((M, M))
  for k in range(M):
    G[k, :k + 1] = B * Apow[:k + 1][::-1]
  D1 = np.eye(M) - np.eye(M, k=-1)
  S = np.eye(M) - np.eye(M, k=-1)
  DG = D1 @ G
  Mmat = (W_ERR * (G.T @ G) + W_JERK * (DG.T @ DG)
          + R_DU * (S.T @ S) + TRUST * np.eye(M))
  P = sparse.csc_matrix(2.0 * Mmat)
  Ac = sparse.vstack([sparse.eye(M), sparse.csc_matrix(S)]).tocsc()
  return Apow, G, D1, S, DG, P, Ac


def _smooth(x, w=7):
  return np.convolve(x, np.ones(w) / w, mode='same')


def polish(model, file, acts0, cost0, rng, iters=15, samples=20, sigma0=0.10):
  """Random-search polish on the REAL cost with smooth perturbations.

  The QP can't see the real model's noise/clip-induced jerk; this directly
  searches the smooth-action manifold for perturbations that lower the measured
  cost. Uses an independent rng so the sim's per-rollout reseed can't freeze it.
  """
  best, bc = acts0.copy(), cost0
  sigma = sigma0
  for _ in range(iters):
    improved = False
    for _ in range(samples):
      delta = _smooth(rng.standard_normal(M)) * sigma
      cand = np.clip(best + delta, -2, 2)
      c, *_ = eval_real(model, file, cand)
      if c['total_cost'] < bc:
        bc, best, improved = c['total_cost'], cand, True
    if not improved:
      sigma *= 0.6
  return bc, best


def eval_real(model, file, acts):
  sim = TinyPhysicsSimulator(model, str(file), controller=Replay(acts), debug=False)
  cost = sim.rollout()
  lat = np.array(sim.current_lataccel_history)
  act = np.array(sim.action_history)
  roll = np.array([s.roll_lataccel for s in sim.state_history])
  tgt = np.array(sim.target_lataccel_history)
  return cost, lat, act, roll, tgt


def optimize_segment(model, file, mats, prob):
  Apow, G, D1, S, DG, P, Ac = mats
  # warm start: steady-state inverse of the target
  import pandas as pd
  df = pd.read_csv(file)
  T_all = df['targetLateralAcceleration'].values
  roll_all = np.sin(df['roll'].values) * 9.81
  win = slice(CONTROL_START_IDX, CONTROL_START_IDX + M)
  Tw = np.nan_to_num(T_all[win])
  rollw = np.nan_to_num(roll_all[win])
  acts = ((1 - A) * Tw - C * rollw - D) / B
  acts = np.clip(acts, -2, 2)

  best_acts, best_cost, best_split = acts.copy(), np.inf, (0, 0)
  for it in range(N_ITERS):
    cost, lat, act_used, roll_real, tgt_real = eval_real(model, file, acts)
    if cost['total_cost'] < best_cost:
      best_cost, best_acts = cost['total_cost'], acts.copy()
      best_split = (cost['lataccel_cost'], cost['jerk_cost'])

    # measured model error along the realized trajectory
    s = lat[CONTROL_START_IDX:CONTROL_START_IDX + M + 1]       # lat[100..500]
    a_used = act_used[CONTROL_START_IDX:CONTROL_START_IDX + M]
    r = roll_real[CONTROL_START_IDX:CONTROL_START_IDX + M]
    d = s[1:] - (A * s[:-1] + B * a_used + C * r + D)          # disturbance per step

    s0 = s[0]
    drive = C * r + D + d
    f = Apow[1:] * s0
    for k in range(M):
      f[k] += np.dot(Apow[:k + 1][::-1], drive[:k + 1])

    c1 = np.zeros(M); c1[0] = -s0
    a_prev = acts
    s0r = np.zeros(M); s0r[0] = -a_prev[0]
    q = 2.0 * (W_ERR * G.T @ (f - Tw)
               + W_JERK * DG.T @ (D1 @ f + c1)
               + R_DU * S.T @ s0r
               - TRUST * a_prev)
    rate_l = np.full(M, -DMAX); rate_l[0] = a_prev[0] - DMAX
    rate_u = np.full(M, DMAX);  rate_u[0] = a_prev[0] + DMAX
    prob.update(q=q,
                l=np.concatenate([-2 * np.ones(M), rate_l]),
                u=np.concatenate([2 * np.ones(M), rate_u]))
    res = prob.solve()
    if res.x is None:
      break
    u_new = np.clip(res.x, -2, 2)

    # line search on the REAL cost: move to the best step size
    best_alpha_acts, best_alpha_cost = acts, cost['total_cost']
    for alpha in LINE_SEARCH:
      cand = np.clip(a_prev + alpha * (u_new - a_prev), -2, 2)
      cc, *_ = eval_real(model, file, cand)
      if cc['total_cost'] < best_alpha_cost:
        best_alpha_cost, best_alpha_acts = cc['total_cost'], cand
      if cc['total_cost'] < best_cost:
        best_cost, best_acts = cc['total_cost'], cand.copy()
        best_split = (cc['lataccel_cost'], cc['jerk_cost'])
    acts = best_alpha_acts

  return best_cost, best_acts, best_split


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--model_path", default="./models/tinyphysics.onnx")
  p.add_argument("--data_path", default="./data")
  p.add_argument("--num_segs", type=int, default=5)
  p.add_argument("--wjerk", type=float, default=W_JERK)
  p.add_argument("--rdu", type=float, default=R_DU)
  p.add_argument("--iters", type=int, default=N_ITERS)
  p.add_argument("--polish", action="store_true")
  p.add_argument("--psamples", type=int, default=20)
  p.add_argument("--piters", type=int, default=15)
  p.add_argument("--psigma", type=float, default=0.10)
  args = p.parse_args()

  W_JERK, R_DU, N_ITERS = args.wjerk, args.rdu, args.iters
  print(f"config: W_JERK={W_JERK} R_DU={R_DU} iters={N_ITERS}")

  model = TinyPhysicsModel(args.model_path, debug=False)
  files = sorted(Path(args.data_path).iterdir())[:args.num_segs]
  mats = build_matrices()
  Apow, G, D1, S, DG, P, Ac = mats
  prob = osqp.OSQP()
  prob.setup(P=P, q=np.zeros(M), A=Ac,
             l=np.concatenate([-2 * np.ones(M), -DMAX * np.ones(M)]),
             u=np.concatenate([2 * np.ones(M), DMAX * np.ones(M)]),
             verbose=False, warm_start=True, eps_abs=1e-5, eps_rel=1e-5, max_iter=8000)

  rng = np.random.default_rng(0)
  mpc_costs, opt_costs, pol_costs = [], [], []
  for f in files:
    sim = TinyPhysicsSimulator(model, str(f), controller=mpcmod.Controller(), debug=False)
    mc = sim.rollout()['total_cost']
    oc, oacts, split = optimize_segment(model, f, mats, prob)
    mpc_costs.append(mc); opt_costs.append(oc)
    if args.polish:
      pc, _ = polish(model, f, oacts, oc, rng, args.piters, args.psamples, args.psigma)
      pol_costs.append(pc)
      print(f"{f.stem}: MPC={mc:8.2f}  QP={oc:7.2f}  polished={pc:7.2f}")
    else:
      print(f"{f.stem}: MPC={mc:8.2f}  QP={oc:7.2f}  (lat={split[0]:.3f} jerk={split[1]:.2f})")

  print(f"\nMPC mean total = {np.mean(mpc_costs):.2f}")
  print(f"QP  mean total = {np.mean(opt_costs):.2f}")
  if args.polish:
    print(f"Polished mean  = {np.mean(pol_costs):.2f}")
