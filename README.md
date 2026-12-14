# 6DoF-grasp-refinement

Reinforcement learning for 6-DoF grasp pose refinement of free-floating objects in zero
gravity. A fixed-base arm has to orient itself and capture a floating connector, then hold
it. Work in progress, aimed at a Syncro 5 arm with a RealSense camera.

The simulation uses a **placeholder arm, not the Syncro 5**. Nothing here has been run on
hardware, and no result below should be read as a Syncro 5 result.

## What is here
- `capture_env/` — MuJoCo + Gymnasium capture environment, scripted baseline, and SAC
  training (plain and residual).
- `connectors/` — D-sub DE-9 and circular plug models (STL + JSON) and the script that
  makes them.
- `PLAN.md` — goals, status, roadmap, related work, and open questions. Read this first.

## Environment
- Zero gravity, fixed-base 6-DoF arm with a parallel-jaw gripper, one free-floating
  connector, 25 Hz control, 12 s episodes.
- Motion tracks: static, drift, tumble, fast_tumble (speeds follow AstroBench's catalog).
- Judge (AstroBench-style, approximate): both fingers at least 0.5 N, gripper closed,
  relative speed at most 0.02 m/s and 0.2 rad/s, pose drift at most 0.01 m and 0.1 rad,
  and the hold still stable at the final step.
  Not an exact port: see `PLAN.md` for the differences.

## Setup
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
Tested with Python 3.12, MuJoCo 4.1.0, gymnasium 1.4.0, stable-baselines3 2.9.2.

## Usage
Run from `capture_env/`:
```bash
# scripted baseline
../.venv/bin/python scripted_baseline.py --track drift --episodes 20

# residual SAC on top of the baseline
../.venv/bin/python train_residual.py train --zero-init --sparse --steps 300000 \
    --episodes 30 --out runs/NAME

# evaluate a model, or the baseline alone (--zero)
../.venv/bin/python train_residual.py eval --model runs/NAME/final.zip
../.venv/bin/python train_residual.py eval --zero --episodes 20
```

## Status
Scripted baseline, D-sub connector, 20 episodes per track, strict judge:

| Track | Success |
|---|---|
| static | 12/20 |
| drift | 14/20 |
| tumble | 9/20 |

- Plain SAC (300k steps) failed: 0/60.
- Residual SAC held baseline performance at 50k steps once it was zero-initialised, the
  gripper was masked out of the residual, and the sparse reward was used.
- A full 300k-step residual run under the strict judge has not finished yet, so there is
  no result showing the learned policy beats the baseline.

## Related work
- AstroBench: Benchmarking Free-Floating Capture and Space Robotic Manipulation
  (arXiv 2610.31064).
- Contact Is Not Capture: Benchmarking and Learning Stable Acquisition of Free-Floating
  Objects in Space (arXiv 2611.37278).
- EARL: Eye-on-Hand Reinforcement Learner for Dynamic Grasping with Active Pose Estimation
  (Huang, Yu, Jain, 2023).

More in `PLAN.md`.
