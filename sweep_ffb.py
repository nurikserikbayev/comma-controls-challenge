"""
In-process gain sweep for the feedforward+PID controller (controllers/ffb.py).

    python sweep_ffb.py --model_path ./models/tinyphysics.onnx --data_path ./data --num_segs 20
"""
import argparse
import numpy as np
from pathlib import Path
from tinyphysics import TinyPhysicsModel, TinyPhysicsSimulator
import controllers.ffb as ffb

# (G_DC, KP, KI, LEAD, SMOOTH)  -- FF fixed at 1.0, KD at 0
CONFIGS = [
  (2.0, 0.00, 0.00, 5, 3),   # pure recalibrated FF (model-quality check)
  (2.0, 0.10, 0.10, 5, 3),   # prev best gains, new FF gain
  (1.8, 0.10, 0.10, 5, 3),   # stronger FF
  (2.2, 0.10, 0.10, 5, 3),   # weaker FF
  (2.0, 0.15, 0.15, 5, 3),
  (2.0, 0.10, 0.20, 5, 3),   # more integral
  (2.0, 0.15, 0.15, 3, 3),   # less lead
  (2.0, 0.15, 0.15, 7, 5),   # more lead, smoother
  (1.9, 0.15, 0.20, 5, 3),
]


def run_config(model, files, cfg):
  ffb.G_DC, ffb.KP, ffb.KI, ffb.LEAD, ffb.SMOOTH = cfg
  ffb.FF, ffb.KD = 1.0, 0.0
  costs = []
  for f in files:
    sim = TinyPhysicsSimulator(model, str(f), controller=ffb.Controller(), debug=False)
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
    print(f"G_DC={cfg[0]:<4} KP={cfg[1]:<5} KI={cfg[2]:<5} LEAD={cfg[3]:<2} SM={cfg[4]:<2}"
          f" | lat={lat:7.3f} jerk={jerk:7.3f} total={tot:8.3f}")

  print("\n=== sorted by total_cost ===")
  for tot, lat, jerk, cfg in sorted(results):
    print(f"total={tot:8.3f}  lat={lat:7.3f}  jerk={jerk:7.3f}  cfg(G_DC,KP,KI,LEAD,SM)={cfg}")
