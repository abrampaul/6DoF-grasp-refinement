"""Scripted baseline: resolved-rate (Jacobian) control to a hand-picked grasp, then close.

Not learned. It checks that the environment and judge work, and gives a success floor
the RL policy has to beat.

Run from this directory:  ../.venv/bin/python scripted_baseline.py --track drift --episodes 10
"""
import argparse

import mujoco
import numpy as np

from capture_env import CaptureEnv


class ScriptedPolicy:
    def __init__(self, env, standoff=0.10, kp_pos=4.0, kp_rot=3.0, damping=0.05, vmax=0.4):
        self.env, self.standoff = env, standoff
        self.kp_pos, self.kp_rot, self.damping, self.vmax = kp_pos, kp_rot, damping, vmax

    def reset(self):
        self.phase = "approach"
        self.n = 0
        self.select()

    def select(self):
        """Pick the symmetric grasp that is cheapest to reach."""
        e = self.env
        _, tR = e.tcp_pose()
        tp, _ = e.tcp_pose()
        best, score = 0, 1e9
        for i in range(e.n_grasps()):
            _, gR = e.grasp_pose_world(i)
            ang = np.arccos(np.clip((np.trace(tR.T @ gR) - 1) / 2, -1, 1))
            gp, _ = e.grasp_pose_world(i)
            s = ang + 4.0 * np.linalg.norm(gp - self.standoff * gR[:, 2] - tp)  # cheapest to reach
            if s < score:
                best, score = i, s
        e.grasp_idx = best

    def act(self):
        e = self.env
        self.n += 1
        if self.phase == "approach" and self.n % 25 == 0:
            self.select()  # object may have rotated; re-pick until the final advance
        gp, gR = e.grasp_pose_world()
        tp, tR = e.tcp_pose()
        goal = gp - self.standoff * gR[:, 2] if self.phase == "approach" else gp
        if self.phase == "approach" and np.linalg.norm(tp - goal) < 0.015:
            self.phase = "advance"
        if self.phase == "advance" and np.linalg.norm(tp - gp) < 0.006:
            self.phase = "close"
        v = self.kp_pos * (goal - tp)
        n = np.linalg.norm(v)
        if n > self.vmax:
            v *= self.vmax / n
        w = self.kp_rot * 0.5 * sum(np.cross(tR[:, i], gR[:, i]) for i in range(3))
        jp = np.zeros((3, e.m.nv)); jr = np.zeros((3, e.m.nv))
        mujoco.mj_jacSite(e.m, e.d, jp, jr, e.tcp)
        J = np.vstack([jp, jr])[:, e.vadr]
        qd = J.T @ np.linalg.solve(J @ J.T + self.damping ** 2 * np.eye(6), np.concatenate([v, w]))
        a = np.zeros(7)
        a[:6] = np.clip(qd / e.max_qd, -1, 1)
        a[6] = 1.0 if self.phase == "close" else -1.0
        return a


def run(track, connector, episodes, seed, render):
    env = CaptureEnv(connector=connector, track=track, shaped=False,
                     render_mode="human" if render else "none")
    pol = ScriptedPolicy(env)
    res = []
    for k in range(episodes):
        env.reset(seed=seed + k)
        env.render()
        pol.reset()
        done = False
        while not done:
            _, r, term, trunc, info = env.step(pol.act())
            done = term or trunc
        outcome = ("success" if info["success"] else "lost" if info["lost"]
                   else "contact_no_retain" if info["contact"] else "no_contact")
        res.append(outcome)
        print(f"  ep {k}: {outcome:18s} t={env.t / env.ctrl_hz:5.2f}s phase={pol.phase}")
    env.close()
    n = len(res)
    print(f"{connector} / {track}: success {res.count('success')}/{n}  "
          f"contact_no_retain {res.count('contact_no_retain')}  no_contact {res.count('no_contact')}  "
          f"lost {res.count('lost')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="static")
    ap.add_argument("--connector", default="dsub_de9_plug")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    run(a.track, a.connector, a.episodes, a.seed, a.render)
