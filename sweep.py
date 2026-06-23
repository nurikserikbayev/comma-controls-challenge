"""
In-process hyperparameter sweep for the constrained MPC controller (controllers/mpc.py).

    python sweep.py --model_path ./models/tinyphysics.onnx --data_path ./data --num_segs 20
"""
import argparse
import numpy as np
from pathlib import Path
from tinyphysics import TinyPhysicsModel, TinyPhysicsSimulator
import controllers.mpc as mpc

# (HORIZON, W_JERK, R_DU, R_U, DMAX, BETA_DIST)
# external integral KI_EXT sweep (BETA_DIST=0, the fragile path disabled).
# (HORIZON, W_JERK, R_DU, R_U, DMAX, KI_EXT)
CONFIGS = [
  (30, 2.0, 5.0, 0.5, 0.2, 0.00),   # no integral ref (lat~4, jerk~15)
  (30, 2.0, 5.0, 0.5, 0.2, 0.02),
  (30, 2.0, 5.0, 0.5, 0.2, 0.05),
  (30, 2.0, 5.0, 0.5, 0.2, 0.10),
  (30, 2.0, 5.0, 0.5, 0.2, 0.20),
  (30, 2.0, 8.0, 0.5, 0.2, 0.05),   # more smoothing
  (30, 2.0, 3.0, 0.5, 0.2, 0.05),   # less smoothing (sharper)
  (30, 1.0, 5.0, 0.5, 0.2, 0.05),   # track harder
  (30, 2.0, 5.0, 0.5, 0.25, 0.05),  # looser slew
  (40, 2.0, 5.0, 0.5, 0.2, 0.05),   # longer horizon
]


def run_config(model, files, cfg):
  mpc.HORIZON, mpc.W_JERK, mpc.R_DU, mpc.R_U, mpc.DMAX, mpc.KI_EXT = cfg
  mpc.BETA_DIST = 0.0
  costs = []
  for f in files:
    sim = TinyPhysicsSimulator(model, str(f), controller=mpc.Controller(), debug=False)
    costs.append(sim.rollout())
  lat = np.mean([c['lataccel_cost'] for c in costs])
  jerk = np.mean([c['jerk_cost'] for c in costs])
  tot = np.mean([c['total_cost'] for c in costs])
  return lat, jerk, tot


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--model_path", default="./models/tinyphysics.onnx")
  p.add_argument("--data_path", default="./data")
  p.add_argument("--num_segs", type=int, default=20)
  args = p.parse_args()

  model = TinyPhysicsModel(args.model_path, debug=False)
  files = sorted(Path(args.data_path).iterdir())[:args.num_segs]

  results = []
  for cfg in CONFIGS:
    lat, jerk, tot = run_config(model, files, cfg)
    results.append((tot, lat, jerk, cfg))
    print(f"H={cfg[0]:<3} W_JERK={cfg[1]:<4} R_DU={cfg[2]:<5} R_U={cfg[3]:<4} DMAX={cfg[4]:<5} KI_EXT={cfg[5]:<4}"
          f" | lat={lat:7.3f} jerk={jerk:7.3f} total={tot:8.3f}")

  print("\n=== sorted by total_cost ===")
  for tot, lat, jerk, cfg in sorted(results):
    print(f"total={tot:8.3f}  lat={lat:7.3f}  jerk={jerk:7.3f}  cfg(H,WJERK,RDU,RU,DMAX,KI_EXT)={cfg}")
