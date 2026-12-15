"""Scripted grasp controller, and grasp choice by kinematic rollout of that same controller.

The planner simulates the controller (kinematics only: perfect joint-velocity tracking, no contact)
for every grasp candidate at once, with the object moving at its current velocity. Among candidates
whose path reaches the close phase within the time budget and stays clear of self-collision
(real meshes, see self_collision_check.py), it picks the one that closes first.
"""
import numpy as np
import pinocchio as pin
import torch

from kinematics import LIMITS, fk_jac
from self_collision_check import MULT, build

APPROACH, ADVANCE, CLOSE = 0, 1, 2


def axis_angle_to_matrix(r):
    """(..., 3) rotation vectors -> (..., 3, 3)."""
    th = r.norm(dim=-1, keepdim=True).unsqueeze(-1)
    k = r / r.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    z = torch.zeros_like(k[..., 0])
    K = torch.stack([z, -k[..., 2], k[..., 1], k[..., 2], z, -k[..., 0], -k[..., 1], k[..., 0], z], -1).reshape(*k.shape[:-1], 3, 3)
    I = torch.eye(3, dtype=r.dtype, device=r.device).expand_as(K)
    return I + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K


def priority_limit(a, b, m):
    """Joint velocities a + s*b with |.| <= m per joint: a (translation) scaled down only if it alone
    exceeds the limit, then the largest s in [0, 1] for b (rotation)."""
    a = a * (m / a.abs().amax(-1, keepdim=True).clamp_min(m))
    inf = torch.full_like(b, float("inf"))
    safe = torch.where(b == 0, torch.ones_like(b), b)
    hi = torch.where(b > 0, (m - a) / safe, torch.where(b < 0, (-m - a) / safe, inf))
    s = hi.amin(-1, keepdim=True).clamp(0.0, 1.0)
    return a + s * b


class Controller:
    """Resolved-rate control: approach a standoff behind the grasp, advance, then close (as in MuJoCo).

    ff: add the velocity of the (moving) goal, from the object's linear and angular velocity.
    limit: "clamp" clips each joint (the env's own limit; distorts the motion when saturated);
           "priority" gives translation the joint-speed budget first and rotation what is left.
    """

    def __init__(self, max_qd, standoff=0.10, kp_pos=4.0, kp_rot=3.0, damping=0.05, vmax=0.4,
                 ff=False, limit="clamp"):
        self.max_qd, self.standoff = max_qd, standoff
        self.kp_pos, self.kp_rot, self.damping, self.vmax = kp_pos, kp_rot, damping, vmax
        self.ff, self.limit = ff, limit

    def __call__(self, tp, tR, J, gp, gR, phase, obj=None):
        """obj: (link position, linear velocity of that point, angular velocity), all world frame; used with ff.
        Returns joint velocities within the limit, and the updated phase."""
        goal = torch.where((phase == APPROACH)[:, None], gp - self.standoff * gR[:, :, 2], gp)
        phase = torch.where((phase == APPROACH) & ((tp - goal).norm(dim=-1) < 0.015), ADVANCE, phase)
        phase = torch.where((phase == ADVANCE) & ((tp - gp).norm(dim=-1) < 0.006), CLOSE, phase)
        v = self.kp_pos * (goal - tp)
        v = v * (self.vmax / v.norm(dim=-1, keepdim=True).clamp_min(self.vmax))
        w = self.kp_rot * 0.5 * torch.cross(tR, gR, dim=1).sum(-1)    # sum_i tR[:, i] x gR[:, i]
        if self.ff and obj is not None:
            op, ov, ow = obj
            v = v + ov + torch.cross(ow, goal - op, dim=-1)             # velocity of the goal point (rigid on the object)
            w = w + ow
        A = J @ J.mT + self.damping ** 2 * torch.eye(6, dtype=J.dtype, device=J.device)
        pinv = lambda x: (J.mT @ torch.linalg.solve(A, x.unsqueeze(-1))).squeeze(-1)
        z = torch.zeros_like(v)
        if self.limit == "priority":
            return priority_limit(pinv(torch.cat([v, z], -1)), pinv(torch.cat([z, w], -1)), self.max_qd), phase
        return pinv(torch.cat([v, w], -1)).clamp(-self.max_qd, self.max_qd), phase


class RolloutPlanner:
    def __init__(self, ctrl, G, grasp_pos, tcp_off, com_off, dt, horizon_s, budget_s, check_every=2):
        self.ctrl, self.G, self.pos = ctrl, G.double(), grasp_pos.double()
        self.tcp_off, self.com_off = tcp_off.double(), com_off.double()
        self.dt, self.steps, self.budget = dt, int(round(horizon_s / dt)), budget_s
        self.check_every = check_every
        self.m, self.g = build(hull=False)
        self.d, self.gd = self.m.createData(), pin.GeometryData(self.g)
        self.arm = [self.m.joints[self.m.getJointId(f"Joint_{i + 1}")].idx_q for i in range(6)]
        self.fin = [(self.m.joints[self.m.getJointId(n)].idx_q, k) for n, k in MULT.items()
                    if self.m.joints[self.m.getJointId(n)].nq == 1]

    def _collides(self, qa, grip=-1.1):
        q = pin.neutral(self.m)
        q[self.arm] = qa
        for i, k in self.fin:
            q[i] = k * grip
        return pin.computeCollisions(self.m, self.d, self.g, self.gd, q, True)

    @torch.no_grad()
    def plan(self, q0, op, oR, v, w):
        """q0 (N, 6) arm joints; object link pose (base frame) and COM velocity (lin, ang; world).
        Returns chosen candidate (N,), predicted close time [s] (inf if none clean), and stats."""
        dev = q0.device
        N, K = len(q0), len(self.G)
        f = lambda x: x.double().repeat_interleave(K, 0)
        q, op, oR, v, w = f(q0), f(op), f(oR), f(v), f(w)
        G = self.G.to(dev).repeat(N, 1, 1)
        pos, c = self.pos.to(dev), self.com_off.to(dev)
        com0 = op + oR @ c
        lo, hi = LIMITS[:, 0].to(dev), LIMITS[:, 1].to(dev)
        phase = torch.zeros(N * K, dtype=torch.long, device=dev)
        t_close = torch.full((N * K,), float("inf"), dtype=torch.float64, device=dev)
        traj = [q.clone()]
        for s in range(self.steps):
            t = s * self.dt
            Rt = axis_angle_to_matrix(w * t) @ oR
            comt = com0 + v * t
            opt = comt - Rt @ c
            gp, gR = opt + Rt @ pos, Rt @ G
            tp, tR, J = fk_jac(q, self.tcp_off.to(dev))
            qd, phase = self.ctrl(tp, tR, J, gp, gR, phase, (opt, v + torch.cross(w, opt - comt, dim=-1), w))
            t_close = torch.where((phase == CLOSE) & t_close.isinf(), torch.tensor(t, dtype=torch.float64, device=dev), t_close)
            if not t_close.isinf().any():
                break
            q = torch.minimum(torch.maximum(q + qd * self.dt, lo), hi)
            if s % self.check_every == self.check_every - 1:
                traj.append(q.clone())
        t_close = t_close.view(N, K).cpu().numpy()
        T = torch.stack(traj, 1).view(N, K, -1, 6).cpu().numpy()
        idx_t = np.arange(T.shape[2]) * self.check_every * self.dt      # time of each stored pose
        choice, when = np.zeros(N, dtype=int), np.full(N, np.inf)
        collided = 0
        for e in range(N):
            for k in np.argsort(t_close[e]):                               # fastest first
                if t_close[e, k] > self.budget:
                    break
                if any(self._collides(x) for x in T[e, k][idx_t <= t_close[e, k]]):
                    collided += 1
                    continue
                choice[e], when[e] = k, t_close[e, k]
                break
            if np.isinf(when[e]):  # nothing clean within budget: the first to close, else candidate 0
                k = int(np.argmin(t_close[e]))
                choice[e] = k if np.isfinite(t_close[e, k]) else 0
        return (torch.tensor(choice, device=dev), when,
                dict(clean=int(np.isfinite(when).sum()), any_close=int(np.isfinite(t_close).any(1).sum()),
                     colliding_candidates_rejected=collided))
