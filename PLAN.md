# 6-DoF Grasp Pose Refinement on Syncro 5 — Project Plan

Last updated: 2026-12-14

## 1. Problem (ISRO research statement)
"6-DoF grasp pose refinement on Syncro 5". In orbit the target object floats, so the
cobot must orient itself (full 6-DoF) to grasp it, rather than the object sitting on a
table. Chosen direction: reinforcement learning on the Syncro 5 arm with a RealSense
camera providing the object pose.

Camera (confirmed 2026-12-15): RealSense D435i, eye-to-hand (fixed in the scene). Perception plan: CAD-based
pose estimator (FoundationPose-style) plus a filter for velocity and latency. Expect the arm and gripper to
block the view in the final approach. Current focus: simulation only.

Assumptions to confirm (not in the repo): which target objects ISRO cares about, ISRO's success metric.

## 2. Approach
Camera -> 6D pose estimate (noisy, delayed) -> RL policy refines the grasp pose and
commands the arm -> capture + stable retention.

Pipeline layers:
1. **Perception**: RealSense RGB-D -> object 6D pose (+ velocity from tracking).
2. **Policy**: RL (SAC), residual on a scripted resolved-rate controller.
3. **Control**: joint-velocity commands on the arm, gripper close on grasp.

Rationale for the residual design: pure SAC failed (0/60); the scripted controller gives
a ~65-80% floor and the residual learns corrections on top, mainly for tumbling targets.

## 3. Simulation testbed (done, in `capture_env/`)
- MuJoCo + Gymnasium, zero gravity, fixed-base 6-DoF arm + parallel-jaw gripper
  (placeholder arm, to be replaced by Syncro 5 model).
- Targets: D-sub DE-9 plug, circular plug (`connectors/`).
- Motion tracks: static, drift, tumble, fast_tumble (AstroBench-style).
- Judge: capture_retain — both fingers >= 0.5 N, rel. speed <= 0.02 m/s and 0.2 rad/s,
  held 1 s.
- Observation delay supported (`obs_delay_s`) to model camera latency.

## 4. Status (2026-12-14)
| Item | State |
|---|---|
| Scripted baseline (D-sub) | static 16/20, drift 17/20, tumble 8/20 |
| Pure SAC 300k | failed, 0/60 |
| Residual SAC, zero-init, gripper masked, sparse reward, 50k check | holds baseline (12/20, 11/20, 6/20) |
| Residual SAC 300k (`runs/res_zero_300k`) | running |

Findings so far: grasp choice must account for travel distance; the residual must start
at zero and must not control the gripper; shaped distance reward degraded a good baseline.
Untested: which of gripper-mask vs sparse-reward fixed the collapse (changed together).

## 4b. Status at handover (2026-12-14) — resume here
Strict-judge results, 30 episodes/track, same seeds (offset 10000), D-sub connector:
| Track | Scripted baseline | Residual SAC 300k (`runs/res_strict_300k`, not in git) |
|---|---|---|
| static | 18/30 | 17/30 |
| drift | 21/30 | 13/30 |
| tumble | 13/30 | 13/30 |
The residual policy does not beat the baseline (drift is worse, likely beyond noise).

Diagnosis of baseline failures (static/drift, 30 episodes):
- No-contact stalls: in all 5 static cases inspected (eps 4, 6, 14, 18, 28) the arm is
  jammed by a link3-link5 self-collision (joint velocity 0 while the controller still
  commands motion; joints far from limits; TCP stops 0.02-0.06 m short of the standoff
  goal). Cause is the placeholder arm geometry and the folded home pose (elbow 2.46 rad).
  Not checked for the other no-contact episodes.
- Lost objects (static 16/20/29, drift 16): near-singular arm (min singular value <= ~0.001);
  on static the object is also knocked 0.58-1.02 m away. What hit it is unconfirmed.
- Scripts used: `diag2.py`, `diag3.py` (scratchpad, not saved in repo).

Next steps, in order:
1. Fix the jam: try a less folded home pose first (then reshape link geometry, or add a
   null-space avoidance term). Re-run the baseline on the same 30 seeds to measure it.
2. Only then retrain the residual (zero-init, sparse). Consider larger scale, dense
   approach reward, per-track residuals, and saving checkpoints during the run.
3. Isaac Sim test on the 5060 Ti PC (see section 8); 3050 laptop is likely too small.
4. Syncro 5 model (URDF/CAD) still needed; arm is a placeholder.

## 4c. Isaac Sim port (updated 2026-12-15), resume here
Replaces the MuJoCo "next steps" in 4b. Code in `isaac_env/` (run scripts with `./run.sh`).
Build order: `robots/syncro5/build_urdf.py` (needs ROS `xacro`), then `isaac_env/build_assets.py`.

Working: Isaac Lab 3.0.0 + Isaac Sim 6.2 (cartpole trained); object speeds match all four tracks;
arm velocity control; gripper tracks without ripple; Jacobian matches measured motion. In a
4-copy trace, hand-placed D-subs stayed put when gripped (about 9 N per finger, rear and side).

Done 2026-12-15:
1. Contact sensors on `link_2` read about 9 N per finger.
2. Pad measured from the convex-hull collision mesh: near closed, its inner face spans z 153.5-201 mm
   on `gripper_base_link` (22 mm wide) and barely moves with the opening. `TCP_OFFSET` is now the pad
   centre, 0.177 m (0.150 was 3.5 mm behind the pad).
3. PhysX reports a steady phantom velocity (up to 19 mm/s, 1-2 rad/s) for an object held still in
   the fingers; more velocity iterations make it worse. The judge (`rel_lin`, `rel_ang`) and the
   object-velocity observations now come from pose differences over each control step. With that,
   `check_physics.py`: 28/32 hand-placed grasps hold through close and shake; all rear grasps hold.
   Side grasps 26 mm off-centre fail: only the pad tip reaches the flange corner and flicks the
   part away (real impact, missed by the object sensor because it reads only the last substep).
4. Baseline ported (`scripted_baseline.py`, batched, one episode per env, both grasp sets).
   256 envs, seed 0, D-sub:

   | Track | fan90, nearest | side, nearest |
   |---|---|---|
   | static | 28% (19/67) | 22% (15/67) |
   | drift | 28% (20/71) | 25% (18/71) |
   | tumble | 3% (2/61) | 5% (3/61) |
   | fast_tumble | 0% (0/57) | 0% (0/57) |

   Nearly all failures are reaching: no contact, still in approach at the 12 s timeout. Once the
   gripper closes, static/drift succeed almost every time. Tumble losses are knocks (no velocity
   feed-forward). This is far below MuJoCo (80%), which used a placeholder arm.

Reach study redone with TCP 0.177 (HOME kept, still best of the new search): nearest choice 27%
(side) / 23% (fan90), path-planned choice over fan90 61% (was 65%). Failures there are self-collision
and joint limits. Isaac runs with `enabled_self_collisions=False`, so self-collision paths pass in sim.

Self-collision along the baseline runs (`self_collision_check.py`, kinematic, real meshes, every 2nd step):
31% (fan90) / 38% (side) of episodes self-collide, but only 3/41 and 3/36 of the successes do.
Clean success: static 18/67, drift 18/71 (fan90). Collisions start about 1 s in: the wrist
(Link_4/5/6) is driven into the base and Link_1 while the arm turns toward a far-side grasp.
Convex hulls (as PhysX uses) are pessimistic: HOME Link_2/Link_4 clearance is 22 mm with hulls and 65 mm with meshes.
So physical self-collision barely changes the baseline numbers. The rollout grasp choice must avoid it, and RL needs it
judged (a judge flag or a termination), or a policy will learn moves the real arm cannot make.

Grasp choice by rollout (done 2026-12-15, `--select rollout`, `grasp_planner.py`): simulates the same
controller kinematically for all 18 fan90 candidates at once (object moving at its current velocity),
rejects paths with self-collision (real meshes), keeps the first to close within 9.5 s. 1 s for 256 envs.
Predicted close times match physics (median error 0.00 s, max 0.32 s). 256 envs, seed 0:

| Track | nearest | rollout | rollout, no self-collision |
|---|---|---|---|
| static | 28% | 75% | 69% (46/67) |
| drift | 28% | 65% | 62% (44/71) |
| tumble | 3% | 15% | 13% (8/61) |
| fast_tumble | 0% | 2% | 2% (1/57) |

A clean path was found for 116/256 envs; 101 of those succeeded. Most remaining failures have no clean
path within budget (the fallback then follows the fastest path, which may self-collide).

Tumble work (2026-12-15, branch `tumble-feedforward`):
- Physical limit: with every joint at <= 0.5 rad/s, the gripper can rotate in place (about the pad
  centre) at a median of only ~0.2 rad/s (10% of axes reach 0.5, none reach 1.0). The grasp point
  itself moves at only ~3 cm/s. So the gripper cannot follow the part's rotation on tumble (0.5 rad/s)
  in most directions, and never on fast_tumble (1.0 rad/s).
- Added to the controller: `--ff` (feed forward the moving goal's velocity), `--limit priority`
  (translation gets the joint-speed budget first, rotation what is left), `--hold` (stop the arm once
  both fingers grip). The rollout planner simulates the same options.
- The judge accepts badly oriented grips: priority limiting raised judged success to 85% while most
  grips closed across the wrong axis or through the mating face. `scripted_baseline.py` now also
  reports grip quality: pinch axis vs connector Y (the 11 mm thickness), and approach from the front.
  Well-aligned success = judged success + pinch within 10 deg + not through the front.

| Track | rollout | + ff + hold | + ff + hold + priority |
|---|---|---|---|
| static | 47/67 | 47/67 | 25/67 |
| drift | 42/71 | 46/71 | 26/71 |
| tumble | 6/61 | 9/61 | 16/61 |
| fast_tumble | 0/57 | 6/57 | 10/57 |
| all (judged success) | 37.1% (41.4%) | 42.2% (46.5%) | 30.1% (84.8%) |

  Best well-aligned config: `--select rollout --ff --hold` (clip-per-joint limit).

Decided 2026-12-15: report both judges. The env sets `success` (AstroBench-style, kept for comparison)
and `success_aligned` (same, plus pinch within 10 deg of the connector's pinch axis and not through
the mating face; `PINCH_AXIS`, `MAX_PINCH_DEG`, `MIN_REAR` in `capture_env.py`). Aligned success is the
headline number and the training target (`reward_aligned = True`).

NEXT, in order:
1. Tumble: target the continuous family of valid grasps (any approach around the pinch axis, and the
   180 deg flip) instead of one fixed frame, so the free rotation absorbs part of the tumble; and
   intercept (aim at the predicted grasp pose at arrival) rather than chase. Pre-closing the fingers
   to just wider than the part would also shorten the ~0.9 s close.
2. Envs with no clean plan: replan periodically; hold still instead of a colliding fallback.
3. Self-collision flag in the judge before any RL; then the residual policy.

Pitfalls found: importer fixed base breaks in cloned envs (use `fix_root_link=True`); PhysX
Jacobian has no row for the fixed base (body index - 1); drive only `gripper_finger_joint`;
use `physics=isaacsim_physx` with Isaac Lab's train script. Camera delay is not ported yet.

## 5. Roadmap
**Phase A — finish sim baseline (now)**
- Evaluate 300k residual vs baseline on identical seeds, 30 episodes/track.
- Diagnose the 3-4/20 no-contact failures in static/drift.
- Improve tumble (rotating-frame target or object-avoiding approach).
- Ablate gripper-mask vs sparse reward.
- Repeat on circular_plug; try fast_tumble.

**Phase B — realism**
- Replace placeholder arm with the Syncro 5 model (URDF/MJCF, joint limits, velocity limits).
- Domain randomisation: object mass/inertia, friction, spawn, spin axes.
- Perception noise and latency in the observation (pose error, dropouts, delay > 0).

**Phase C — perception**
- RealSense setup, calibration (hand-eye), pose estimator for the target(s).
- Replace ground-truth object pose in the policy input with estimator output.
- Evaluate end-to-end pose-error sensitivity.

**Phase D — hardware**
- Sim-to-real on Syncro 5 against a floating/suspended target (air-bearing, gantry, or
  hand-moved target as proxy for zero-g).
- Safety limits, torque/speed caps, e-stop.

**Phase E — deliverables**
- Results table vs scripted baseline across tracks; ablations; write-up for ISRO.

## 6. Related work
Read from abstracts and search summaries only; full texts not read. Details marked
"not in abstract" still need checking in the papers.

**Benchmark and task definition**
- *AstroBench: Benchmarking Free-Floating Capture and Space Robotic Manipulation* —
  Wang, Deng, Lu, Jia, Huang, Zhu (Astroup Lab / HIT), arXiv 2610.31064, 22 Oct 2026.
  Fixed-base arm capturing loose objects in a spacecraft cabin; four initial-motion
  tracks; 2 workcells, 9 tasks, 29 task-target combinations, 8,414 Objaverse instances.
  Existing checkpoints do poorly: frozen pi0.5 DROID captured 2/200 static and 4/200
  moving targets; a cube-specific ACT policy got 8/10 static and 6/10 moving.
  Code: https://github.com/AstroUpLab/AstroBench
  Not in abstract: force/hold/velocity thresholds, track parameters, robot, sim vs real.
  Repo check (2026-12-14, `astrobench/protocol.py`, protocol version
  `capture-retain/0.1-draft`, status "draft_uncalibrated"):
  - Match ours: 0.5 N min finger force, 1.0 s hold, 0.02 m/s and 0.2 rad/s relative
    speed, 12 s horizon, zero gravity, fixed base, and all four tracks
    (static 0/0, drift 0.02/0, tumble 0.02/0.5, fast_tumble 0.05/1.0).
  - Differ, ours is more lenient:
    1. Success must still hold at the final sample (stable window ends at the 12 s
       horizon). We stop at the first 1 s hold.
    2. Extra checks: gripper `closed` true, no forbidden contact, not `escaped`, and
       relative pose drift within 0.01 m / 0.1 rad of where the stable segment began.
       We check none of these.
  - Differ, geometry: linear velocity along world X and angular along world Z, sign from
    the seed; ours uses random directions. `escaped` uses a task workspace boundary
    (no number found); ours is |object| > 1.3 m from the tool.
  - Not found in repo files read: policy action space, observation contents, camera
    latency, spawn distribution, simulator, baseline results.
  - The "paper used ~0.2 N" comment in our code IS supported: see the paper check below
    (0.2 N in the paper's experiments, 0.5 N in the repo's draft protocol).

  Paper check (full PDF read, Appendix A, 2026-12-14):
  - Experiments' native capture predicate: gripper closure above 0.05 rad, contact on
    both fingers above 0.2 N, opposing forces, contact geometry consistent with object
    and fingers, fresh contact data, and a confirmation window limiting relative
    displacement to 10 mm and rotation to 0.2 rad. pi0.5 version: 1 s window (16 samples
    at 15 Hz), no relative-velocity threshold. ACT version: 15 consecutive samples with
    speed gates of 0.05 m/s and 1 rad/s.
  - Success there = predicate satisfied at least once within the budget. It is NOT "still
    held at the end". Our strict end-of-episode rule follows the repo's `protocol.py`
    scorer, not the paper's experiments. Report which one we use.
  - Setup: Isaac Sim / Isaac Lab, GPU PhysX, RTX 4090; fixed-base Franka Panda with a
    Robotiq 2F-85; zero gravity; physics 120 Hz, control 15 Hz; absolute joint-position
    actions plus a binary gripper; external + wrist RGB 640x480 resized to 224x224.
    Horizons: 25 s (pi0.5), 20 s (ACT); the released planner spec says 12 s.
  - Experiments used much gentler motion than the catalog tracks: 0.006 m/s along world
    x and 0.08 rad/s about world z. Our tracks use the catalog values.
  - Results: pi0.5 6/400 overall (2/200 static, 4/200 moving); ACT 14/20 (8/10 static,
    6/10 moving), on one cube at ten development positions, not a held-out test.
  - Discussion: pi0.5 runs 15 actions (1 s) open-loop before re-observing, which may hurt
    moving targets; paper proposes a within-policy scheduling test. Spawn distribution
    and camera mount not stated in the text read.
  - Implication: simulator choice matters for comparison. The benchmark ran in Isaac Sim
    (see section 8); we use MuJoCo, so numbers are not directly comparable.
- *Contact Is Not Capture: Benchmarking and Learning Stable Acquisition of Free-Floating
  Objects in Space* — Wang et al., arXiv 2611.37278, 27 Nov 2026. Separates contact,
  stable retention and target loss. Learned models touch 95.3-97.7% of targets but
  retain only 80.1-87.8%. Proposes Astro 0, a lightweight actor on a frozen VLA
  conditioned on observation age and robot state; 87.8% stable retention, +4.61 points
  over the DynamicVLA + RL Token baseline. 20,000 demonstrations over 20 object groups.
  Relevance: matches our retention-based judge and our `age` observation; its own
  baselines are VLA-based, ours is a scripted controller plus residual SAC.

**Perception-in-the-loop RL grasping**
- *EARL: Eye-on-Hand Reinforcement Learner for Dynamic Grasping with Active Pose
  Estimation* — Huang, Yu, Jain, 2023. Active pose tracking plus RL on an eye-on-hand
  arm, grasping moving objects without explicit motion prediction. Closest to our
  RealSense-on-gripper plan.
- *6-DoF Closed-Loop Grasping with RL* — Herland, Bach, Misimi, 2024. Eye-in-hand RGB-D,
  off-policy max-entropy actor-critic, binary reward, domain randomisation; 86% mean
  zero-shot real success.

**RL for free-floating capture**
- Beigomi and Zhu, 2024: SAC with tactile sensing for soft capture, pre-grasp, and domain
  randomisation for pre-capture of moving targets.
- Zhang et al., 2026: SAC with hindsight replay and control barrier functions for
  dual-arm on-orbit capture.
- Lei et al., 2023: image-input capture under unknown dynamics, imitation pre-training.

**Classical and testbed references**
- Aghili, 2013: optimal pre- and post-grasp planning for a tumbling, drifting free-floater.
  A candidate baseline for our weak tumble track.
- Al Ali et al., 2024: 6-DoF hardware-in-the-loop ground testbed with gravity
  compensation. A model for Phase D.
- Papadopoulos, Aghili, Ma, 2021: survey of space manipulation and capture dynamics.

**Takeaways for us**
- Contact is not success: keep the retention judge and report contact, retention and
  loss separately (we already do).
- Generalist policies transfer badly to capture; task-specific policies work. This
  supports a small purpose-built policy over a large pretrained one.
- Simulation was the setting in the capture papers read; real-hardware validation (our
  Phases C and D) would be a differentiator.

## 7. Open questions
- Does ISRO's statement specify the target object(s) and success metric?
- How will zero-gravity floating be reproduced on real hardware?
- Syncro 5 command rate. (The driver has a velocity controller.)
- (Settled 2026-12-14: use the vendor default gripper, Feetech two-finger.)
- Is the 12 s horizon and 0.5 N threshold appropriate for the real task?

## 8. Simulator and robot model
**Switching to Isaac Sim** (decided 2026-12-14). The MuJoCo env stays as the reference
baseline. AstroBench also uses Isaac Sim / Isaac Lab, so results become easier to compare.

Simulator (desktop: RTX 5060 Ti 16 GB, driver 580.196.07, Ubuntu 24.04):
- Isaac Sim 6.2.0 in `~/isaac-sim-6.2.0`; Isaac Lab v3.0.0 (install in progress) in `~/IsaacLab` (the release that
  targets 6.2). Older Isaac Sim 5.1.0 is still in `~/isaac-sim`.
- Zero-gravity GPU test passed on both: 0.02 m/s for 2 s moved exactly 0.04 m.

Robot: **Addverb Syncro 5**, https://github.com/HumanoidAddverb/Syncro_5 (checked at 4e9a0a2).
- It is NOT HEAL. `heal.urdf` in older copies of the vendor workspace is a different arm.
- `robots/syncro5/build_urdf.py` builds a plain URDF from a clone in `~/Syncro_5`. No licence is
  declared, so vendor files stay out of this repo (`robots/*/generated/` is git-ignored).
- The vendor URDF has generic limits (+-3 rad, 3 rad/s). The script applies the robot-side values
  from `robot_config_info.h`: J1 +-3.1, J2 -1.5..1.7, J3 -1.5..3.3, J4 +-2.9, J5 +-1.5,
  J6 +-6.26 rad, 60 Nm. The ROS driver rejects velocity commands above **0.5 rad/s**.
- Gripper: Addverb two-finger (vendor config `gripper_type: 5`, Feetech), one driven joint,
  -1.1 open to 0.28 closed, other finger joints mimic it. FT sensor off in the vendor config.
- Addverb also publishes Isaac USDs (https://github.com/HumanoidAddverb/syncro_isaac_sim, no
  licence). Arm masses and limits match the URDF. Its gripper is a full closed-loop linkage; we
  use the URDF mimic version because it is simpler to run in parallel.
- Import test (Isaac Sim 5.1, not yet 6.2): 14 DoF, arm holds. The gripper swung for seconds at
  part-closed targets because the 5.1 URDF importer creates **acceleration** drives. With a
  **force** drive (kp 20, kd 1, armature 0.005, rigid mimic joints: natural frequency 0) it
  reaches -1.1, -0.5, 0.0 and 0.2 with no visible error or ripple. Grasping not tested.
- Consequences: the placeholder allowed 1 rad/s, so home pose, spawn range, grasp offsets and
  the scripted baseline must be redone, and the 12 s horizon may be tight at 0.5 rad/s.

## 9. How to run
From `capture_env/` with `../.venv/bin/python`:
- Baseline: `scripted_baseline.py --track drift --episodes 20`
- Residual train: `train_residual.py train --zero-init --sparse --steps 300000 --out runs/NAME`
- Residual eval: `train_residual.py eval --model runs/NAME/final.zip` (add `--zero` for baseline)
- Note: the shell wraps `grep`; use `command grep` in scripts and watchers.
