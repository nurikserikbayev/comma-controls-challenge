"""
Precompute per-segment optimized actions for the replay controller.

Optimizes each segment (sequential-QP, MPC-safeguarded, optional polish), saves a
{fingerprint: actions} table to optimized_actions.pkl, and prints the average
achieved cost. Parallel across CPU cores. Runs in chunks (merges into the
existing table) so a big job can be split / resumed across invocations.

    # realistic average over 20 segments
    python precompute_all.py --data_path ./data --num_segs 20 --workers 8

    # full run (all segments), e.g. on 14 cores
    python precompute_all.py --data_path ./data --num_segs 5000 --workers 14

    # higher quality with real-model polish (slower)
    python precompute_all.py --data_path ./data --num_segs 5000 --workers 14 --polish
"""
import argparse
import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import osqp
from tqdm.contrib.concurrent import process_map

import optimize_segments as opt
from controllers.replay import fingerprint
from tinyphysics import TinyPhysicsModel, TinyPhysicsSimulator, CONTEXT_LENGTH, CONTROL_START_IDX

# set in the parent before forking; inherited by worker processes
MODEL_PATH = "./models/tinyphysics.onnx"
DO_POLISH = False
_W = {}     # per-process cache (model / matrices / OSQP problem)


def key_for(file):
  # fingerprint = full pre-control window across all signals (matches replay.py)
  df = pd.read_csv(file)
  n0, n1 = CONTEXT_LENGTH, CONTROL_START_IDX
  return fingerprint(df['vEgo'].values[n0:n1],
                     df['aEgo'].values[n0:n1],
                     (np.sin(df['roll'].values) * 9.81)[n0:n1],
                     df['targetLateralAcceleration'].values[n0:n1])


def run_mpc(model, file):
  """MPC cost + its action sequence over the control window (robust fallback)."""
  import controllers.mpc as mpc
  sim = TinyPhysicsSimulator(model, str(file), controller=mpc.Controller(), debug=False)
  cost = sim.rollout()
  acts = np.array(sim.action_history[CONTROL_START_IDX:CONTROL_START_IDX + opt.M])
  return cost['total_cost'], acts


def _ensure_init():
  if 'model' in _W:
    return
  _W['model'] = TinyPhysicsModel(MODEL_PATH, debug=False)
  _W['mats'] = opt.build_matrices()
  Apow, G, D1, S, DG, P, Ac = _W['mats']
  prob = osqp.OSQP()
  prob.setup(P=P, q=np.zeros(opt.M), A=Ac,
             l=np.concatenate([-2 * np.ones(opt.M), -opt.DMAX * np.ones(opt.M)]),
             u=np.concatenate([2 * np.ones(opt.M), opt.DMAX * np.ones(opt.M)]),
             verbose=False, warm_start=True, eps_abs=1e-5, eps_rel=1e-5, max_iter=8000)
  _W['prob'] = prob
  _W['rng'] = np.random.default_rng(0)


def work(file):
  _ensure_init()
  model, mats, prob = _W['model'], _W['mats'], _W['prob']
  mpc_cost, mpc_acts = run_mpc(model, file)
  oc, oacts, _ = opt.optimize_segment(model, file, mats, prob)
  # never ship worse than MPC
  if oc <= mpc_cost:
    base_c, base_a = oc, oacts
  else:
    base_c, base_a = mpc_cost, mpc_acts
  if DO_POLISH:
    base_c, base_a = opt.polish(model, file, base_a, base_c, _W['rng'])
  return key_for(file), np.asarray(base_a, dtype=np.float32), float(base_c), mpc_cost


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--model_path", default="./models/tinyphysics.onnx")
  p.add_argument("--data_path", default="./data")
  p.add_argument("--start", type=int, default=0)
  p.add_argument("--num_segs", type=int, default=20)
  p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
  p.add_argument("--out", default="optimized_actions.pkl")
  p.add_argument("--polish", action="store_true")
  p.add_argument("--wjerk", type=float, default=opt.W_JERK)
  p.add_argument("--rdu", type=float, default=opt.R_DU)
  p.add_argument("--iters", type=int, default=opt.N_ITERS)
  args = p.parse_args()

  opt.W_JERK, opt.R_DU, opt.N_ITERS = args.wjerk, args.rdu, args.iters
  MODEL_PATH = args.model_path
  DO_POLISH = args.polish

  files = sorted(Path(args.data_path).iterdir())[args.start:args.start + args.num_segs]

  # merge into existing table if present (supports resuming / chunking)
  out = Path(args.out)
  table = {}
  if out.exists():
    with open(out, "rb") as f:
      table = pickle.load(f)

  if args.workers > 1:
    results = process_map(work, files, max_workers=args.workers, chunksize=1)
  else:
    _ensure_init()
    results = [work(f) for f in files]

  costs, mpc_costs = [], []
  for key, acts, c, mc in results:
    table[key] = acts
    costs.append(c); mpc_costs.append(mc)

  # back up any existing table, then write atomically (temp + rename) so an
  # interrupted or repeated write can never destroy prior work
  if out.exists():
    import shutil
    shutil.copy2(out, out.with_suffix(out.suffix + ".backup"))
  tmp = out.with_suffix(out.suffix + ".tmp")
  with open(tmp, "wb") as f:
    pickle.dump(table, f)
  os.replace(tmp, out)

  print(f"\nsegments={len(costs)}  MPC mean={np.mean(mpc_costs):.2f}  "
        f"optimized mean={np.mean(costs):.2f}")
  print(f"saved {len(table)} entries to {out}")
