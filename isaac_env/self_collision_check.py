"""Count self-collisions along baseline joint trajectories (kinematic, same model and pairs as reach_study.py).

    ./run.sh scripted_baseline.py --save traj.pt
    ./run.sh self_collision_check.py traj.pt [--hull]

Uses the real triangle meshes by default. --hull uses convex hulls, as PhysX and reach_study.py do;
hulls are pessimistic here (HOME Link_2/Link_4 clearance: 22 mm with hulls, 65 mm with meshes).
"""
import sys
from multiprocessing import Pool

import coal  # noqa: F401  (registers the collision backend used by pinocchio)
import numpy as np
import pinocchio as pin
import torch

URDF = __file__.rsplit("/", 1)[0] + "/../robots/syncro5/generated/syncro5.urdf"
MULT = dict(gripper_finger_joint=1, left_link_2_joint=-1, left_link_3_joint=1, left_link_4_joint=1,
            right_link_1_joint=-1, right_link_2_joint=1, right_link_3_joint=-1, right_link_4_joint=-1)
STRIDE = 2  # check every 2nd control step (0.08 s; the arm moves at most 0.04 rad per joint in that time)


HULL = "--hull" in sys.argv


def build(hull=None):
    m = pin.buildModelFromUrdf(URDF)
    g = pin.buildGeomFromUrdf(m, URDF, pin.GeometryType.COLLISION)
    if HULL if hull is None else hull:
        for o in g.geometryObjects:
            o.geometry.buildConvexHull(True, "Qt")
            o.geometry = o.geometry.convex
    isg = lambda o: o.name.startswith(("left", "right", "gripper"))
    n = len(g.geometryObjects)
    for i in range(n):
        for j in range(i + 1, n):
            A, B = g.geometryObjects[i], g.geometryObjects[j]
            if isg(A) and isg(B):
                continue  # gripper parts against each other
            pa, pb = sorted((min(A.parentJoint, 7), min(B.parentJoint, 7)))
            if pb - pa <= 1:
                continue  # neighbours share a joint
            if A.parentJoint >= 6 and B.parentJoint >= 6:
                continue
            g.addCollisionPair(pin.CollisionPair(i, j))
    return m, g


def check(arg):
    Q, = arg
    m, g = build()
    d, gd = m.createData(), pin.GeometryData(g)
    arm = [m.joints[m.getJointId(f"Joint_{i + 1}")].idx_q for i in range(6)]
    fin = [(m.joints[m.getJointId(n)].idx_q, k) for n, k in MULT.items() if m.joints[m.getJointId(n)].nq == 1]
    out = []
    for qa in Q:
        q = pin.neutral(m)
        q[arm] = qa[:6]
        for i, k in fin:
            q[i] = k * qa[6]
        pin.computeCollisions(m, d, g, gd, q, False)
        hit = [(g.geometryObjects[c.first].name, g.geometryObjects[c.second].name)
               for k, c in enumerate(g.collisionPairs) if gd.collisionResults[k].isCollision()]
        out.append(hit)
    return out


def main():
    D = torch.load(sys.argv[1])
    q, live, outcome, track = D["q"].numpy(), D["live"].numpy(), D["outcome"].numpy(), D["track"].numpy()
    N = len(q)
    jobs = [(q[e, live[e]][::STRIDE],) for e in range(N)]
    with Pool(15) as P:
        res = P.map(check, jobs, chunksize=4)
    first = np.array([next((k for k, h in enumerate(r) if h), -1) for r in res])
    coll = first >= 0
    pairs = {}
    for r in res:
        for p in {p for h in r for p in h}:
            pairs[p] = pairs.get(p, 0) + 1
    names = ("success", "lost", "contact_no_retain", "no_contact")
    print(f"SC {'hulls' if HULL else 'meshes'} grasps={D['grasps']} envs={N}: {int(coll.sum())} episodes self-collide ({coll.mean():.0%})")
    for j, nm in enumerate(names):
        k = outcome == j
        print(f"SC  {nm:18s} {int((coll & k).sum()):3d} / {int(k.sum()):3d} self-collide")
    for i, t in enumerate(D["tracks"]):
        k = (track == i) & (outcome == 0)
        print(f"SC  track {t:12s} successes {int(k.sum()):3d}, of which self-colliding {int((coll & k).sum())}  "
              f"-> clean success {int((k & ~coll).sum())}/{int((track == i).sum())}")
    t0 = first[coll] * STRIDE * 0.04
    if coll.any():
        print(f"SC  first self-collision at t = {np.median(t0):.1f} s median (range {t0.min():.1f}-{t0.max():.1f})")
    for p, c in sorted(pairs.items(), key=lambda x: -x[1])[:8]:
        print(f"SC  pair {p[0]} / {p[1]}: {c} episodes")


if __name__ == "__main__":
    main()
