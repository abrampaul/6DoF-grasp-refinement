"""Zero-gravity capture environment (MuJoCo + Gymnasium).

A fixed-base 6-DoF arm with a parallel-jaw gripper must capture a free-floating
connector. Success follows the AstroBench-style "capture_retain" judge: stable
retention (both fingers pressing, low relative speed, held for 1 s), not mere contact.

Placeholder arm and gripper (see arm_mjcf.py) -- swap for the Syncro 5 when available.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from arm_mjcf import (ARM_JOINTS, FINGER_BODIES, FINGER_JOINTS, MAX_QD, OBJ_BODY, TCP_SITE,
                      build_mjcf)

ROOT = Path(__file__).resolve().parent
MODELS = ROOT.parent / "connectors" / "models"

# (linear speed m/s, angular speed rad/s) -- the four AstroBench motion tracks
TRACKS = {
    "static": (0.0, 0.0),
    "drift": (0.02, 0.0),
    "tumble": (0.02, 0.5),
    "fast_tumble": (0.05, 1.0),
}

# Hand-picked grasps, in the connector frame (origin = mating face centre, +Z = mating dir).
#   pos      : where the finger-pad centre should be
#   approach : direction the gripper travels (tool +z); the gripper starts on the opposite side
#   pinch    : axis along which the fingers close (tool y)
#
# Each connector has several symmetric candidates (equivalent grasps); the policy chooses
# the one that is easiest to reach. D-sub: pinch the body across Y, approach from +-X.
# Circular: pinch the barrel across any diameter (8 approach angles), pinch = axis x approach.
def _circular_candidates(n=8):
    out = []
    for k in range(n):
        a = 2 * np.pi * k / n
        ap = np.array([np.cos(a), np.sin(a), 0.0])
        out.append((tuple(ap), tuple(np.cross([0, 0, 1.0], ap))))
    return out


GRASPS = {
    "dsub_de9_plug": dict(pos=(0.0, 0.0, -0.014),
                          candidates=[((-1, 0, 0), (0, 1, 0)), ((1, 0, 0), (0, 1, 0)),
                                      ((-1, 0, 0), (0, -1, 0)), ((1, 0, 0), (0, -1, 0))]),
    "circular_plug": dict(pos=(0.0, 0.0, -0.040), candidates=_circular_candidates()),
}

# Judge thresholds (AstroBench public draft values; the paper's own runs used ~0.2 N)
MIN_FORCE_N = 0.5
HOLD_S = 1.0
MAX_REL_LIN = 0.02
MAX_REL_ANG = 0.2
MAX_DRIFT_M = 0.01     # AstroBench: object pose may not drift from where the stable segment began
MAX_DRIFT_RAD = 0.1
MIN_CLOSED = 0.1       # fingers must have closed at least this fraction of the stroke


def rot6d(R):
    return np.concatenate([R[:, 0], R[:, 1]])


def look(approach, pinch):
    """Rotation with columns (x, y, z): z = approach, y = pinch (orthogonalised)."""
    z = np.asarray(approach, float); z = z / np.linalg.norm(z)
    y = np.asarray(pinch, float); y = y - y.dot(z) * z; y = y / np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], axis=1)


class CaptureEnv(gym.Env):
    metadata = {"render_modes": ["none", "human", "rgb_array"]}

    def __init__(self, connector="dsub_de9_plug", track="drift", horizon_s=12.0,
                 ctrl_hz=25, shaped=True, obs_delay_s=0.0, stroke=0.045,
                 render_mode="none", seed=None, home=None, timestep=0.004,
                 spawn_ahead=(0.12, 0.28)):
        super().__init__()
        self.connector, self.track = connector, track
        self.shaped, self.stroke, self.render_mode = shaped, stroke, render_mode
        self.spawn_ahead = spawn_ahead  # metres in front of the gripper; keep inside arm reach
        self.ctrl_hz = ctrl_hz
        self.dt = 1.0 / ctrl_hz
        self.substeps = int(round(self.dt / timestep))
        self.max_steps = int(horizon_s * ctrl_hz)
        self.obs_delay_steps = int(round(obs_delay_s * ctrl_hz))
        self.home = np.array(home if home is not None else [0.0, -0.59, 2.462, -0.301, 0.0, 0.0])
        self.max_qd = MAX_QD
        self._rng = np.random.default_rng(seed)

        xml = build_mjcf(MODELS / connector, connector, stroke=stroke, timestep=timestep)
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self._ik = mujoco.MjData(self.m)
        n = lambda t, s: mujoco.mj_name2id(self.m, t, s)
        J, B = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY
        self.qadr = [self.m.jnt_qposadr[n(J, j)] for j in ARM_JOINTS]
        self.vadr = [self.m.jnt_dofadr[n(J, j)] for j in ARM_JOINTS]
        self.fq = [self.m.jnt_qposadr[n(J, j)] for j in FINGER_JOINTS]
        self.obj_id = n(B, OBJ_BODY)
        self.obj_q = self.m.jnt_qposadr[n(J, "obj_free")]
        self.obj_v = self.m.jnt_dofadr[n(J, "obj_free")]
        self.tcp = n(mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
        self.finger_ids = [n(B, b) for b in FINGER_BODIES]
        self.arm_act = list(range(6))
        self.fin_act = [6, 7]
        self._viewer = None
        self.observation_space = spaces.Box(-np.inf, np.inf, (30,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (7,), np.float32)  # 6 joint vel + gripper

    # ---------------------------------------------------------------- state access
    def tcp_pose(self, d=None):
        d = d or self.d
        return d.site_xpos[self.tcp].copy(), d.site_xmat[self.tcp].reshape(3, 3).copy()

    def _vel(self, objtype, idx):
        res = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, objtype, idx, res, 0)  # world frame
        return res[3:].copy(), res[:3].copy()  # linear, angular

    def tcp_vel(self):
        return self._vel(mujoco.mjtObj.mjOBJ_SITE, self.tcp)

    def obj_state(self):
        pos = self.d.xpos[self.obj_id].copy()
        R = self.d.xmat[self.obj_id].reshape(3, 3).copy()
        lin, ang = self._vel(mujoco.mjtObj.mjOBJ_XBODY, self.obj_id)
        return pos, R, lin, ang

    def grasp_pose_world(self, idx=None):
        """World pose (position, rotation) of grasp candidate idx (default: self.grasp_idx)."""
        g = GRASPS[self.connector]
        pos, R, _, _ = self.obj_state()
        ap, pi = g["candidates"][self.grasp_idx if idx is None else idx]
        return pos + R @ np.array(g["pos"]), R @ look(ap, pi)

    def n_grasps(self):
        return len(GRASPS[self.connector]["candidates"])

    def finger_forces(self):
        f = np.zeros(2)
        force = np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            for k, fid in enumerate(self.finger_ids):
                if {b1, b2} == {fid, self.obj_id}:
                    mujoco.mj_contactForce(self.m, self.d, i, force)
                    f[k] += force[0]
        return f

    def arm_q(self):
        return np.array([self.d.qpos[a] for a in self.qadr])

    def _obs(self):
        q = self.arm_q()
        qd = np.array([self.d.qvel[a] for a in self.vadr])
        grip = self.d.qpos[self.fq[0]] / self.stroke
        tp, tR = self.tcp_pose()
        tlin, tang = self.tcp_vel()
        op, oR, olin, oang = self.obj_state()
        self._buf.append((tR.T @ (op - tp), tR.T @ oR, tR.T @ (olin - tlin), tR.T @ (oang - tang)))
        rp, rR, rl, ra = self._buf[0]  # object info may be stale (camera latency)
        age = (len(self._buf) - 1) * self.dt
        left = 1.0 - self.t / self.max_steps
        return np.concatenate([q, qd, [grip], rp, rot6d(rR), rl, ra, [left, age]]).astype(np.float32)

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        rng = self._rng
        mujoco.mj_resetData(self.m, self.d)
        for a, qj in zip(self.qadr, self.home):
            self.d.qpos[a] = qj
        for a in self.fq:
            self.d.qpos[a] = self.stroke  # open
        self.d.ctrl[self.fin_act] = self.stroke
        mujoco.mj_forward(self.m, self.d)
        tp, tR = self.tcp_pose()
        pos = tp + tR @ np.array([rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08),
                                  rng.uniform(*self.spawn_ahead)])
        quat = rng.normal(size=4); quat /= np.linalg.norm(quat)
        v, w = TRACKS[self.track]
        vd = rng.normal(size=3); vd /= np.linalg.norm(vd)
        wd = rng.normal(size=3); wd /= np.linalg.norm(wd)
        self.d.qpos[self.obj_q:self.obj_q + 3] = pos
        self.d.qpos[self.obj_q + 3:self.obj_q + 7] = quat  # (w, x, y, z)
        mujoco.mj_forward(self.m, self.d)
        R =self.d.xmat[self.obj_id].reshape(3, 3)
        self.d.qvel[self.obj_v:self.obj_v + 3] = v * vd
        self.d.qvel[self.obj_v + 3:self.obj_v + 6] = R.T @ (w * wd)  # free-joint ang vel is local
        mujoco.mj_forward(self.m, self.d)
        self.grasp_idx = 0
        self.t, self.hold, self.ever_contact = 0, 0.0, False
        self._anchor = None
        self._buf = collections.deque(maxlen=self.obs_delay_steps + 1)
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        self.d.ctrl[self.arm_act] = a[:6] * self.max_qd
        self.d.ctrl[self.fin_act] = self.stroke * (1.0 - a[6]) / 2.0  # -1 open ... +1 closed
        f = np.zeros(2)
        for _ in range(self.substeps):
            mujoco.mj_step(self.m, self.d)
            f += self.finger_forces()
        f /= self.substeps  # mean contact force over the control step (a real sensor is filtered)
        self.t += 1
        if self._viewer is not None:
            self._viewer.sync()

        tp, tR = self.tcp_pose()
        tlin, tang = self.tcp_vel()
        op, oR, olin, oang = self.obj_state()
        rel_lin, rel_ang = np.linalg.norm(olin - tlin), np.linalg.norm(oang - tang)
        both = bool((f >= MIN_FORCE_N).all())
        self.ever_contact |= bool((f > 0).any())
        closed = bool(self.d.qpos[self.fq[0]] <= self.stroke * (1.0 - MIN_CLOSED))
        stable = both and closed and rel_lin <= MAX_REL_LIN and rel_ang <= MAX_REL_ANG
        if stable:
            rel_p, rel_R = tR.T @ (op - tp), tR.T @ oR
            if self._anchor is None:
                self._anchor = (rel_p, rel_R)
            dp = np.linalg.norm(rel_p - self._anchor[0])
            dr = np.arccos(np.clip((np.trace(self._anchor[1].T @ rel_R) - 1) / 2, -1, 1))
            if dp > MAX_DRIFT_M or dr > MAX_DRIFT_RAD:  # slipped: start a new candidate segment
                self._anchor = (rel_p, rel_R)
                self.hold = 0.0
            self.hold += self.dt
        else:
            self._anchor, self.hold = None, 0.0
        timeout = self.t >= self.max_steps
        # AstroBench capture_retain: stable for >= HOLD_S and still stable at the final sample
        held = self.hold >= HOLD_S
        success = bool(held and timeout)
        lost = bool(np.linalg.norm(op) > 1.3)

        reward = 1.0 if success else 0.0
        reward += 0.02 if held else 0.0  # retention bonus while holding
        if self.shaped:
            gp, gR = self.grasp_pose_world()
            ang = np.arccos(np.clip((np.trace(tR.T @ gR) - 1) / 2, -1, 1))
            reward += -0.05 * np.linalg.norm(tp - gp) - 0.01 * ang + (0.02 if both else 0.0)
            reward -= 0.001 * float(np.sum(a[:6] ** 2))
        reward -= 0.5 if lost else 0.0
        info = dict(success=success, held=held, lost=lost, contact=self.ever_contact, hold=self.hold,
                    force=f, rel_lin=rel_lin, rel_ang=rel_ang)
        return self._obs(), float(reward), bool(lost), bool(timeout), info

    def render(self):
        if self.render_mode == "human" and self._viewer is None:
            import mujoco.viewer
            self._viewer = mujoco.viewer.launch_passive(self.m, self.d)

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
