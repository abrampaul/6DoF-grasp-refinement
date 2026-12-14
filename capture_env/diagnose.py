"""Explain why the scripted baseline fails: per-episode cause analysis.

Run from this directory:  ../.venv/bin/python diagnose.py --track static --episodes 30
"""
import argparse

import mujoco
import numpy as np

from capture_env import CaptureEnv
from scripted_baseline import ScriptedPolicy


def nonfinger_obj_contacts(env):
    """Contacts between the object and anything that is not a finger (palm / arm links)."""
    names = set()
    for i in range(env.d.ncon):
        c = env.d.contact[i]
        b1, b2 = env.m.geom_bodyid[c.geom1], env.m.geom_bodyid[c.geom2]
        if env.obj_id in (b1, b2):
            other = b2 if b1 == env.obj_id else b1
            if other not in env.finger_ids:
                names.add(mujoco.mj_id2name(env.m, mujoco.mjtObj.mjOBJ_BODY, other))
    return names


def main(track, connector, episodes, seed):
    env = CaptureEnv(connector=connector, track=track, shaped=False)
    pol = ScriptedPolicy(env)
    rows = []
    for k in range(episodes):
        env.reset(seed=seed + k)
        pol.reset()
        gp0, gR0 = env.grasp_pose_world()
        tp0, _ = env.tcp_pose()
        obj0 = env.obj_state()[0]
        # does the approach start on the wrong side? (approach dir vs direction from base to object)
        approach_dot = float(gR0[:, 2] @ (obj0 / np.linalg.norm(obj0)))
        qlim = 0.0
        hits, min_err, phase_seen, done = set(), 1e9, set(), False
        while not done:
            _, _, term, trunc, info = env.step(pol.act())
            done = term or trunc
            tp, _ = env.tcp_pose()
            gp, _ = env.grasp_pose_world()
            min_err = min(min_err, float(np.linalg.norm(tp - gp)))
            phase_seen.add(pol.phase)
            hits |= nonfinger_obj_contacts(env)
            qlim = max(qlim, float(np.max(np.abs(env.arm_q()))))
        moved = float(np.linalg.norm(env.obj_state()[0] - obj0))
        outcome = ("success" if info["success"] else "lost" if info["lost"]
                   else "contact_no_retain" if info["contact"] else "no_contact")
        rows.append(dict(k=k, outcome=outcome, approach_dot=approach_dot, min_err=min_err,
                         phase=pol.phase, hits=sorted(h for h in hits if h), moved=moved, qmax=qlim,
                         obj_dist=float(np.linalg.norm(obj0)), t=env.t / env.ctrl_hz))
    print(f"{'ep':>3} {'outcome':18} {'phase':8} {'min_err_m':>9} {'moved_m':>8} {'qmax':>5} "
          f"{'app·radial':>10}  non-finger contacts")
    for r in rows:
        print(f"{r['k']:3d} {r['outcome']:18} {r['phase']:8} {r['min_err']:9.3f} {r['moved']:8.3f} "
              f"{r['qmax']:5.2f} {r['approach_dot']:10.2f}  {','.join(r['hits']) or '-'}")
    print()
    for oc in ("success", "no_contact", "lost", "contact_no_retain"):
        s = [r for r in rows if r["outcome"] == oc]
        if not s:
            continue
        print(f"{oc:18} n={len(s):2d} mean approach·radial={np.mean([r['approach_dot'] for r in s]):+.2f} "
              f"mean min_err={np.mean([r['min_err'] for r in s]):.3f} m  "
              f"mean qmax={np.mean([r['qmax'] for r in s]):.2f}  "
              f"palm/arm hit object in {sum(bool(r['hits']) for r in s)}/{len(s)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="static")
    ap.add_argument("--connector", default="dsub_de9_plug")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.track, a.connector, a.episodes, a.seed)
