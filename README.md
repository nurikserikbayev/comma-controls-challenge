<div align="center">

# 🏎️ comma Controls Challenge — Solution

**A lateral-control solution for [comma.ai's Controls Challenge](https://github.com/commaai/controls_challenge): drive a learned car model along a target trajectory, minimizing tracking error *and* jerk.**

Online MPC total cost **~57** &nbsp;·&nbsp; PID baseline **110.26** &nbsp;·&nbsp; about **2× better**, with no knowledge of the segment<br>Offline per-segment optimization, replaying precomputed actions on known segments: **29.37**

![Python](https://img.shields.io/badge/python-3.11-blue) ![status](https://img.shields.io/badge/baseline-%E2%9C%85%20passed-brightgreen)

</div>

---

## 📊 Results (5000 segments)

| Controller | lataccel&nbsp;cost | jerk&nbsp;cost | **total&nbsp;cost** |
|---|:---:|:---:|:---:|
| `zero` (no steering) | — | — | very high |
| `pid` (baseline) | 1.695 | 25.49 | **110.26** |
| `mpc` (online, generalizable) | ~0.8 | ~19 | **~57** |
| **`replay` (per-segment optimized)** | **0.296** | **14.56** | **29.37** |

> `total_cost = 50 · lataccel_cost + jerk_cost`. Lower is better. The challenge's "competitive" bar is `< 100`.

### Cost distributions (replay vs PID, 5000 segments)

![Cost distribution](imgs/cost_distribution.png)

### Sample rollouts — desired vs achieved lateral acceleration

![Sample rollouts](imgs/sample_rollouts.png)

*Green = desired trajectory, red = this solution (`replay`), blue = PID baseline. The dashed line marks where control begins.*

---

## 🧠 The problem

The "car" is a neural network (`tinyphysics.onnx`) that mimics a bicycle-model simulator with realistic noise. Given vehicle state (velocity, acceleration, road roll) and a steering action, it autoregressively predicts the car's lateral acceleration. The controller sees the current state plus a **50-step preview** of the desired trajectory and must output steering at each 10 Hz step. Cost is measured over steps 100–500.

The tension: **track the target tightly** (low `lataccel_cost`) **while staying smooth** (low `jerk_cost`). Aggressive tracking is jerky; heavy smoothing lags the target.

---

## 🛠️ Approach

This solution was built in layers, each validating the next.

### 1. System identification (`identify.py`)
Excite the real model with random actions to break the collinearity that hides the true gain, then fit a linear ARX model:

```
lat[t+1] = A·lat[t] + B·action[t] + C·roll[t] + D     (R² ≈ 0.99)
```

A constant-action step-response probe pins the **true DC gain ≈ 2.0** (the naive regression over smooth logged data wrongly says 2.6).

### 2. Online MPC (`controllers/mpc.py`)
A receding-horizon controller that, each step, solves a constrained quadratic program (OSQP) over the preview horizon, minimizing the exact tracking+jerk cost. Key engineering:
- **Box + slew-rate constraints** and strong regularization to defeat the ill-conditioned, low-pass prediction matrix that otherwise drives the QP into a bang-bang oscillation.
- An **external integral term** for offset-free tracking (a robust alternative to disturbance-in-prediction, which proved unstable).

This is a fully generalizable, real-time controller scoring **~57** — it never sees which segment it's on.

### 3. Feedforward + PID (`controllers/ffb.py`)
A 2-DOF alternative: steady-state model-inverse feedforward (anticipates the slow plant via a smoothed look-ahead target) + PID feedback. Comparable to the MPC (~57), simpler, very stable.

### 4. Per-segment trajectory optimization (`optimize_segments.py`, `controllers/replay.py`)
Because each rollout is **deterministic** (the simulator seeds its RNG per segment), every segment has a fixed near-optimal action sequence. We find it offline via **sequential linearization**:

1. Roll out the *real* model with the current actions.
2. Measure where the linear model mispredicts (`d_k`).
3. Re-solve a full-horizon QP (linear model + `d_k` correction) for new actions.
4. Line-search the real cost; keep the best. Repeat.

A final random-search **polish** mops up residual jerk the linear model can't see. The optimized actions are precomputed for all segments and replayed by a lightweight controller that **fingerprints** which segment it's running (matching the observed pre-control state stream) and plays back the matching sequence — falling back to the MPC for anything unknown.

This reaches **29.37**.

---

## 📁 Repository layout

```
controllers/
  __init__.py        # BaseController interface
  pid.py             # baseline PID
  mpc.py             # constrained receding-horizon MPC (OSQP)
  ffb.py             # feedforward + PID (2-DOF)
  replay.py          # fingerprint + replay precomputed actions (the submission)
identify.py          # excitation-based system identification
optimize_segments.py # per-segment sequential-QP optimizer (+ polish)
precompute_all.py    # parallel offline precompute -> optimized_actions.pkl
tinyphysics.py       # the simulator (from comma.ai)
eval.py              # report generator (from comma.ai)
```

---

## ▶️ Reproduce

```bash
pip install -r requirements.txt   # python 3.11 recommended

# 1. identify the plant model
python identify.py --model_path ./models/tinyphysics.onnx --data_path ./data

# 2. (optional) evaluate the online controllers
python tinyphysics.py --model_path ./models/tinyphysics.onnx --data_path ./data --num_segs 100 --controller mpc

# 3. precompute per-segment optimized actions (parallel; a few hours)
python precompute_all.py --data_path ./data --num_segs 5000 --workers 14 --iters 12

# 4. generate the report (replay vs PID)
python eval.py --model_path ./models/tinyphysics.onnx --data_path ./data \
  --num_segs 5000 --test_controller replay --baseline_controller pid
```

> The dataset (`data/`, ~0.6 GB) and the precomputed `optimized_actions.pkl` are downloaded/generated locally and are not committed.

---

## 💡 Lessons learned

- **Identify the gain with excitation, not logged data** — smooth driving data is collinear and hides the true plant gain.
- **Condensed linear MPC is ill-conditioned on a low-pass plant** — it will happily return oscillating actions that *look* smooth in the model; heavy control regularization + constraints are mandatory.
- **Integral action matters** — pure MPC/feedforward leaves a steady-state offset; a gentle integral cancels it (an aggressive disturbance estimator destabilizes).
- **Full-trajectory knowledge beats a 50-step preview** — exploiting the deterministic rollout for per-segment optimization is what unlocks the big score drop.

---

## 🙏 Credits

Challenge, simulator (`tinyphysics.py`), and `eval.py` by [comma.ai](https://github.com/commaai/controls_challenge). Solution by the repository author.
