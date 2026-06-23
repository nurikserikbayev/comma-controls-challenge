"""
One-shot system identification for the MPC controller.

Runs the REAL tinyphysics model with random-walk (excitation) actions so the
steer->lataccel gain is actually identifiable (smooth logged data is collinear
and hides the true gain). Fits  lat_{t+1} = A*lat + B*action + C*roll + D.

Usage:
    python identify.py --model_path ./models/tinyphysics.onnx --data_path ./data --num_segs 40

Paste the printed PRIOR line into controllers/mpc.py.
"""
import argparse
import glob
import numpy as np
from tinyphysics import TinyPhysicsModel, TinyPhysicsSimulator, CONTROL_START_IDX
from controllers import BaseController


class Excite(BaseController):
  def __init__(self, seed, step=0.4):
    self.rng = np.random.RandomState(seed)
    self.a = 0.0
    self.step = step

  def update(self, target, current, state, future_plan):
    self.a = float(np.clip(self.a + self.rng.uniform(-self.step, self.step), -2.0, 2.0))
    return self.a


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--model_path", default="./models/tinyphysics.onnx")
  p.add_argument("--data_path", default="./data")
  p.add_argument("--num_segs", type=int, default=40)
  args = p.parse_args()

  model = TinyPhysicsModel(args.model_path, debug=False)
  files = sorted(glob.glob(f"{args.data_path}/*.csv"))[:args.num_segs]

  X, Y = [], []
  for i, f in enumerate(files):
    np.random.seed(i)
    sim = TinyPhysicsSimulator(model, f, controller=Excite(i), debug=False)
    sim.rollout()
    lat = np.array(sim.current_lataccel_history)
    act = np.array(sim.action_history)
    roll = np.array([s.roll_lataccel for s in sim.state_history])
    n = min(len(lat), len(act), len(roll))
    for t in range(CONTROL_START_IDX, n - 1):
      X.append([lat[t], act[t], roll[t], 1.0])
      Y.append(lat[t + 1])

  X, Y = np.array(X), np.array(Y)
  m = np.isfinite(X).all(1) & np.isfinite(Y)
  X, Y = X[m], Y[m]
  theta, *_ = np.linalg.lstsq(X, Y, rcond=None)
  r2 = 1 - np.sum((Y - X @ theta) ** 2) / np.sum((Y - Y.mean()) ** 2)
  A, B, C, D = theta
  print(f"\nrows={len(Y)}  R2={r2:.4f}  resid_std={np.std(Y - X @ theta):.4f}")
  print(f"steady-state gain lat/action = {B/(1-A):.3f},  roll gain = {C/(1-A):.3f}")
  print("\n--- paste into controllers/mpc.py ---")
  print(f"PRIOR = np.array([{A:.5f}, {B:.5f}, {C:.5f}, {D:.5f}])")
