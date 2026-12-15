"""Batched Syncro 5 forward kinematics (base_link -> gripper_base_link), read from the URDF."""
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

URDF = Path(__file__).resolve().parent.parent / "robots/syncro5/generated/syncro5.urdf"


def _rpy(r, p, y):
    c, s = torch.cos, torch.sin
    r, p, y = (torch.tensor(float(v), dtype=torch.float64) for v in (r, p, y))
    Rx = torch.tensor([[1, 0, 0], [0, c(r), -s(r)], [0, s(r), c(r)]], dtype=torch.float64)
    Ry = torch.tensor([[c(p), 0, s(p)], [0, 1, 0], [-s(p), 0, c(p)]], dtype=torch.float64)
    Rz = torch.tensor([[c(y), -s(y), 0], [s(y), c(y), 0], [0, 0, 1]], dtype=torch.float64)
    return Rz @ Ry @ Rx


def _chain(tip="gripper_base_link"):
    joints = {j.find("child").get("link"): j for j in ET.parse(URDF).getroot().findall("joint")}
    out, link = [], tip
    while link in joints:
        j = joints[link]
        o = j.find("origin")
        xyz = torch.tensor([float(v) for v in o.get("xyz").split()], dtype=torch.float64)
        axis = None
        if j.get("type") == "revolute":
            axis = torch.tensor([float(v) for v in j.find("axis").get("xyz").split()], dtype=torch.float64)
        out.append((xyz, _rpy(*o.get("rpy").split()), axis))
        link = j.find("parent").get("link")
    return out[::-1]


CHAIN = _chain()


def _limits():
    lim = {j.get("name"): j.find("limit") for j in ET.parse(URDF).getroot().findall("joint")}
    return torch.tensor([[float(lim[f"Joint_{i}"].get("lower")), float(lim[f"Joint_{i}"].get("upper"))]
                         for i in range(1, 7)], dtype=torch.float64)


LIMITS = _limits()  # (6, 2) arm joint limits [rad]


def fk(q):
    """q: (N, 6) -> position (N, 3) and rotation (N, 3, 3) of gripper_base_link in the base frame."""
    n = len(q)
    p = torch.zeros(n, 3, dtype=q.dtype, device=q.device)
    R = torch.eye(3, dtype=q.dtype, device=q.device).repeat(n, 1, 1)
    i = 0
    for xyz, rot, axis in CHAIN:
        p = p + R @ xyz.to(q)
        R = R @ rot.to(q)
        if axis is not None:
            a, t = axis.to(q), q[:, i, None, None]
            K = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]).to(q)
            R = R @ (torch.eye(3).to(q) + torch.sin(t) * K + (1 - torch.cos(t)) * K @ K)
            i += 1
    return p, R


def fk_jac(q, tcp_off):
    """q: (N, 6), tcp_off: (3,) on gripper_base_link -> grasp point (N, 3), rotation (N, 3, 3), 6x6 Jacobian (N, 6, 6)."""
    n = len(q)
    p = torch.zeros(n, 3, dtype=q.dtype, device=q.device)
    R = torch.eye(3, dtype=q.dtype, device=q.device).repeat(n, 1, 1)
    axes, origins = [], []
    i = 0
    for xyz, rot, axis in CHAIN:
        p = p + R @ xyz.to(q)
        R = R @ rot.to(q)
        if axis is not None:
            a, t = axis.to(q), q[:, i, None, None]
            axes.append(R @ a)
            origins.append(p)
            K = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]).to(q)
            R = R @ (torch.eye(3).to(q) + torch.sin(t) * K + (1 - torch.cos(t)) * K @ K)
            i += 1
    tp = p + R @ tcp_off.to(q)
    A, O = torch.stack(axes, -1), torch.stack(origins, -1)            # (N, 3, 6)
    J = torch.cat([torch.cross(A, tp.unsqueeze(-1) - O, dim=1), A], 1)
    return tp, R, J
