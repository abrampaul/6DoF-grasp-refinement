"""Scripted baseline, ported from capture_env/scripted_baseline.py (MuJoCo), batched over envs.

Resolved-rate (Jacobian) control to the cheapest grasp candidate: approach to a standoff behind
it, advance, close. Not learned; it checks the env and judge and gives the floor RL must beat.
Each env runs exactly one episode; results are reported per track.

    ./run.sh scripted_baseline.py --num_envs 256 --grasps fan90 [--select rollout]
"""
import argparse
import time

from isaaclab.app import add_launcher_args, launch_simulation

ap = argparse.ArgumentParser()
ap.add_argument("--num_envs", type=int, default=256)
ap.add_argument("--grasps", default="fan90", help="grasp set in capture_env.GRASP_SETS")
ap.add_argument("--tracks", default="static,drift,tumble,fast_tumble")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--select", default="nearest", choices=["nearest", "rollout"],
                help="grasp choice: cheapest by angle+distance (MuJoCo), or by kinematic rollout of the controller")
ap.add_argument("--ff", action="store_true", help="feed forward the moving grasp's velocity")
ap.add_argument("--limit", default="clamp", choices=["clamp", "priority"],
                help="joint-speed limit: clip each joint, or translation first then rotation")
ap.add_argument("--hold", action="store_true", help="stop the arm once both fingers grip")
ap.add_argument("--save", default="", help="write joint trajectories and outcomes to this .pt file")
add_launcher_args(ap)
args = ap.parse_args()

import torch  # noqa: E402

from capture_env import (GRASP_POS, GRASP_SETS, HOLD_S, MAX_QD, MIN_FORCE_N, OBJ_COM, TCP_OFFSET, CaptureEnv, CaptureEnvCfg,  # noqa: E402
                         rot_angle)
from grasp_planner import ADVANCE, APPROACH, CLOSE, Controller, RolloutPlanner  # noqa: E402,F401

class ScriptedPolicy:
    def __init__(self, env, cands, select="nearest", ff=False, limit="clamp", hold=False):
        self.env, self.mode, self.hold = env, select, hold
        dev, n = env.device, env.num_envs
        a = torch.tensor([c[0] for c in cands], device=dev)
        p = torch.tensor([c[1] for c in cands], device=dev)
        self.G = torch.stack([p, torch.cross(a, p, dim=-1), a], -1)     # (K, 3, 3) grasp frames, connector frame
        self.pos = torch.tensor(GRASP_POS, device=dev)
        self.ctrl = Controller(MAX_QD, ff=ff, limit=limit)
        self.gripped = torch.zeros(n, dtype=torch.bool, device=dev)
        self.phase = torch.zeros(n, dtype=torch.long, device=dev)
        self.n = torch.zeros(n, dtype=torch.long, device=dev)
        self.idx = torch.zeros(n, dtype=torch.long, device=dev)
        self.pred_close = torch.full((n,), float("inf"), device=dev)   # planner's predicted close time [s]
        self.close_t = torch.full((n,), float("inf"), device=dev)      # actual
        self.close_ang = torch.full((n,), float("nan"), device=dev)    # gripper vs grasp frame angle when closing starts [rad]
        if select == "rollout":
            budget = env.cfg.episode_length_s - HOLD_S - 1.5               # leave time to close the gripper and hold
            self.planner = RolloutPlanner(self.ctrl, self.G, self.pos, torch.tensor(TCP_OFFSET), torch.tensor(OBJ_COM),
                                          env.step_dt, horizon_s=budget + 0.5, budget_s=budget)

    def grasps(self):
        op, oR, _, _ = self.env.obj_state()
        return op + (oR @ self.pos), oR.unsqueeze(1) @ self.G         # (N, 3), (N, K, 3, 3)

    def reset(self, ids):
        if len(ids) == 0:
            return
        self.phase[ids] = APPROACH
        self.n[ids] = 0
        self.close_t[ids] = float("inf")
        self.gripped[ids] = False
        if self.mode == "rollout":
            self.plan(ids)
        else:
            self.select(ids)

    def plan(self, ids):
        e = self.env
        op, oR, v, w = e.obj_state()
        q0 = e.robot.data.default_joint_pos.torch[ids][:, e.arm_ids]
        idx, when, self.stats = self.planner.plan(q0, op[ids] - e.scene.env_origins[ids], oR[ids], v[ids], w[ids])
        self.idx[ids] = idx
        self.pred_close[ids] = torch.tensor(when, dtype=torch.float, device=e.device)

    def select(self, ids):
        """Pick the candidate that is cheapest to reach: rotation angle + 4 x distance to its standoff."""
        if len(ids) == 0:
            return
        gp, gR = self.grasps()
        tp, tR, _, _ = self.env.tcp_state()
        K = gR.shape[1]
        ang = rot_angle(tR[ids, None].expand(-1, K, 3, 3), gR[ids])
        dist = (gp[ids, None] - self.ctrl.standoff * gR[ids, :, :, 2] - tp[ids, None]).norm(dim=-1)
        self.idx[ids] = (ang + 4.0 * dist).argmin(-1)

    def act(self):
        e = self.env
        self.n += 1
        if self.mode == "nearest":  # object may have rotated; re-pick until the final advance
            self.select(torch.nonzero((self.phase == APPROACH) & (self.n % 25 == 0)).squeeze(-1))
        gp, gR = self.grasps()
        gR = gR[torch.arange(e.num_envs, device=e.device), self.idx]
        tp, tR, _, _ = e.tcp_state()
        op, _, ov, ow = e.obj_state()
        qd, self.phase = self.ctrl(tp, tR, e.tcp_jacobian(), gp, gR, self.phase, (op, ov, ow))
        if self.hold:  # once both fingers grip, stop the arm instead of chasing the object it now carries
            f = getattr(e, "force", None)
            if f is not None:
                self.gripped |= (self.phase == CLOSE) & (f >= MIN_FORCE_N).all(-1)
            qd = torch.where(self.gripped[:, None], 0.0, qd)
        now = (self.n - 1).float() * e.step_dt
        start = (self.phase == CLOSE) & self.close_t.isinf()
        self.close_ang = torch.where(start, rot_angle(tR, gR), self.close_ang)
        self.close_t = torch.where(start, now, self.close_t)
        a = torch.zeros(e.num_envs, 7, device=e.device)
        a[:, :6] = qd / MAX_QD
        a[:, 6] = torch.where(self.phase == CLOSE, 1.0, -1.0)
        return a


def main():
    cfg = CaptureEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.tracks = tuple(args.tracks.split(","))
    cfg.seed = args.seed
    with launch_simulation(cfg, args):
        env = CaptureEnv(cfg)
        env.reset()
        pol = ScriptedPolicy(env, GRASP_SETS[args.grasps], args.select, args.ff, args.limit, args.hold)
        N, dev = env.num_envs, env.device
        t0 = time.time()
        pol.reset(torch.arange(N, device=dev))
        print(f"RESULT selection '{args.select}' took {time.time() - t0:.1f} s", getattr(pol, "stats", ""))
        pred = pol.pred_close.clone()
        track = env.track.clone()
        outcome = torch.full((N,), -1, dtype=torch.long, device=dev)  # 0 success, 1 lost, 2 contact, 3 no contact
        phase_at_end = torch.zeros(N, dtype=torch.long, device=dev)
        first_close = torch.full((N,), float("inf"), device=dev)
        first_ang = torch.full((N,), float("nan"), device=dev)
        held_R = torch.full((N, 3, 3), float("nan"), device=dev)     # object rotation in the grasp frame, final step
        aligned = torch.zeros(N, dtype=torch.bool, device=dev)
        traj, live = [], []  # arm + gripper joint positions after each step, and whether the first episode was running
        while (outcome < 0).any():
            running = outcome < 0
            _, _, term, trunc, _ = env.step(pol.act())
            if args.save:
                # read before the auto-reset of finished envs would matter: joint_pos is post-reset for those,
                # so mark them not live on their final step
                q = env.robot.data.joint_pos.torch
                traj.append(torch.cat([q[:, env.arm_ids], q[:, env.grip_ids[:1]]], -1).cpu())
                live.append((running & ~(term | trunc)).cpu())
            done = (term | trunc) & (outcome < 0)
            first_close = torch.where(running, pol.close_t, first_close)  # close time in the first episode
            first_ang = torch.where(running, pol.close_ang, first_ang)
            if done.any():
                res = torch.where(env.success, 0, torch.where(env.lost, 1, torch.where(env.final_contact, 2, 3)))
                outcome = torch.where(done, res, outcome)
                held_R = torch.where(done[:, None, None], env.rel_R, held_R)  # set before the auto-reset
                aligned = torch.where(done, env.success_aligned, aligned)
                phase_at_end = torch.where(done, pol.phase, phase_at_end)
                pol.reset(torch.nonzero(term | trunc).squeeze(-1))
        names = ("success", "lost", "contact_no_retain", "no_contact")
        print(f"RESULT grasps={args.grasps} select={args.select} ff={args.ff} limit={args.limit} hold={args.hold} envs={N} seed={args.seed}")
        for i, t in enumerate(cfg.tracks):
            k = track == i
            m = int(k.sum())
            counts = "  ".join(f"{nm} {int((outcome[k] == j).sum())}" for j, nm in enumerate(names))
            ph = "  ".join(f"{nm} {int((phase_at_end[k] == j).sum())}" for j, nm in enumerate(("approach", "advance", "close")))
            print(f"RESULT {t:12s} n={m:3d} success {(outcome[k] == 0).float().mean():.0%}  | {counts}  | phase at end: {ph}")
        print(f"RESULT all success {(outcome == 0).float().mean():.1%}")
        # grip quality of successes: fingers close along hand x, so they should pinch the connector's Y (thickness)
        pinch = torch.rad2deg(torch.arccos(held_R[:, 0, 1].abs().clamp(max=1)))
        rear = held_R[:, 2, 2]                  # approach . connector +Z: > 0 from behind, < 0 through the mating face
        for i, t in enumerate(cfg.tracks):
            k = (track == i) & (outcome == 0)
            if k.any():
                p = pinch[k]
                print(f"RESULT grip quality {t:12s} successes {int(k.sum()):3d}: pinch axis off connector Y median {float(p.median()):5.1f} deg, "
                      f"within 10 deg {int((p <= 10).sum()):3d}, within 20 deg {int((p <= 20).sum()):3d}; from the front {int((rear[k] < -0.1).sum())}")
        print("RESULT judged success:  " + "  ".join(f"{t} {int(((outcome == 0) & (track == i)).sum())}/{int((track == i).sum())}"
                                                  for i, t in enumerate(cfg.tracks)) + f"  all {(outcome == 0).float().mean():.1%}")
        print("RESULT aligned success: " + "  ".join(f"{t} {int((aligned & (track == i)).sum())}/{int((track == i).sum())}"
                                                  for i, t in enumerate(cfg.tracks)) + f"  all {aligned.float().mean():.1%}")
        deg = torch.rad2deg(first_ang)
        for i, t in enumerate(cfg.tracks):
            for j, nm in ((0, "success"), (None, "all closed")):
                k = (track == i) & deg.isfinite() & ((outcome == j) if j is not None else True)
                if k.any():
                    d = deg[k]
                    print(f"RESULT orient. error at close, {t:12s} {nm:10s} n={int(k.sum()):3d}: median {float(d.median()):5.1f} deg, "
                          f"90th pct {float(d.quantile(0.9)):5.1f}, max {float(d.max()):5.1f}")
        if args.select == "rollout":
            p, c = pred.cpu(), first_close.cpu()
            ok = p.isfinite()
            both = ok & c.isfinite()
            print(f"RESULT planner: clean path predicted for {int(ok.sum())}/{N}; of those, closed in sim {int(both.sum())}, "
                  f"success {int(((outcome.cpu() == 0) & ok).sum())}; success without a clean plan {int(((outcome.cpu() == 0) & ~ok).sum())}")
            if both.any():
                dt = (c[both] - p[both]).abs()
                print(f"RESULT close time sim - predicted: median {float((c[both] - p[both]).median()):+.2f} s, |err| max {float(dt.max()):.2f} s")
        if args.save:
            torch.save(dict(q=torch.stack(traj, 1), live=torch.stack(live, 1), outcome=outcome.cpu(),
                            track=track.cpu(), tracks=cfg.tracks, grasps=args.grasps), args.save)
            print("saved", args.save)
        env.close()


if __name__ == "__main__":
    main()
