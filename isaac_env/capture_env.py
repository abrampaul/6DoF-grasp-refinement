"""Zero-gravity capture with the Addverb Syncro 5 (Isaac Lab, GPU-parallel).

Port of ../capture_env/capture_env.py: same connectors, motion tracks, observation layout and
"capture_retain" judge. Differences: real arm limits (0.5 rad/s), Addverb's two-finger gripper,
PhysX instead of MuJoCo. Numbers are not comparable with the MuJoCo ones.

Frames: the grasp frame sits on gripper_base_link, +z = approach, +x = closing direction.
Quaternions are (x, y, z, w), as in Isaac Lab 3.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import axis_angle_from_quat, matrix_from_quat, quat_conjugate, quat_mul

GEN = Path(__file__).resolve().parent / "generated"

# (linear m/s, angular rad/s): the four AstroBench motion tracks
TRACKS = {"static": (0.0, 0.0), "drift": (0.02, 0.0), "tumble": (0.02, 0.5), "fast_tumble": (0.05, 1.0)}

ARM = [f"Joint_{i}" for i in range(1, 7)]
GRIP = "gripper_finger_joint"
# finger joints follow GRIP with these signs (vendor URDF mimic tags)
GRIP_SIGN = {GRIP: 1, "left_link_2_joint": -1, "left_link_3_joint": 1, "left_link_4_joint": 1,
             "right_link_1_joint": -1, "right_link_2_joint": 1, "right_link_3_joint": -1, "right_link_4_joint": -1}
GRIP_OPEN, GRIP_CLOSED = -1.1, 0.28
MAX_QD = 0.5  # rad/s, limit enforced by Addverb's driver
# best of 96 start poses in a kinematic reach test (self-collision and joint limits checked)
HOME = [0.0, 0.81, 0.89, -0.79, -0.80, -0.11]
TCP_OFFSET = (0.0, 0.0, 0.177)  # on gripper_base_link: centre of the link_2 pad face (z 153.5-201 mm when nearly closed)

# judge, as in the MuJoCo env
MIN_FORCE_N, HOLD_S = 0.5, 1.0
MAX_REL_LIN, MAX_REL_ANG = 0.02, 0.2
MAX_DRIFT_M, MAX_DRIFT_RAD = 0.01, 0.1
MIN_CLOSED = 0.1
# Second judge, grip alignment (not in AstroBench): the held grip must close the fingers (hand x) across
# the connector's pinch axis, and must not come in through the mating face (hand z . connector +Z).
# Both are reported: `success` (AstroBench-style, comparable) and `success_aligned` (what we optimise).
PINCH_AXIS = {"dsub_de9_plug": 1}   # connector-frame axis the fingers must pinch: Y, the 11 mm thickness
MAX_PINCH_DEG = 10.0
MIN_REAR = -0.1                     # cos of the approach vs connector +Z; below this the grip is through the front

# Grasps in the connector frame (origin = mating-face centre, +Z = mating direction).
# pos: where the pad centre (TCP) goes; each candidate is (approach = tool +z, pinch = tool +x,
# the axis the fingers close along). The D-sub is pinched across its 11 mm thickness (Y).
def _fan(degrees):
    return [((math.sin(math.radians(t)), 0.0, math.cos(math.radians(t))), (0.0, k, 0.0)) for t in degrees for k in (1.0, -1.0)]


GRASP_POS = (0.0, 0.0, -0.014)
OBJ_COM = (0.0, 0.0, -0.01)  # object centre of mass in its frame; must match build_assets.OBJ_COM
GRASP_SETS = {
    "side": [((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
             ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)), ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0))],  # as in MuJoCo
    "fan90": _fan([-90, -67.5, -45, -22.5, 0, 22.5, 45, 67.5, 90]),                          # side through rear
}

_LINK6 = "{ENV_REGEX_NS}/Robot/Geometry/base_link/Link_1/Link_2/Link_3/Link_4/Link_5/Link_6/gripper_base_link"


def _finger(side):
    return f"{_LINK6}/{side}_link_1/{side}_link_2"  # link_2 carries the fingertip pad


@configclass
class CaptureSceneCfg(InteractiveSceneCfg):
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(GEN / "syncro5/syncro5/syncro5.usda"),
            activate_contact_sensors=True, fix_root_link=True,
            rigid_props=PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=1.0),
            articulation_props=PhysxArticulationCfg(enabled_self_collisions=False,
                                                    solver_position_iteration_count=16,
                                                    solver_velocity_iteration_count=1),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={**dict(zip(ARM, HOME)), **{j: s * GRIP_OPEN for j, s in GRIP_SIGN.items()}}),
        actuators={
            "arm": ImplicitActuatorCfg(joint_names_expr=["Joint_[1-6]"], stiffness=0.0, damping=200.0,
                                       joint_effort_limit=60.0, joint_velocity_limit=1.0, armature=0.02),
            # one motor; the other finger joints follow it through the mimic constraint
            "gripper": ImplicitActuatorCfg(joint_names_expr=[GRIP], stiffness=20.0, damping=1.0,
                                           joint_effort_limit=1.0, joint_velocity_limit=3.0, armature=0.005),
            "followers": ImplicitActuatorCfg(joint_names_expr=[j for j in GRIP_SIGN if j != GRIP],
                                             stiffness=0.0, damping=0.0, joint_effort_limit=1.0, armature=0.0005),
        },
    )
    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(GEN / "dsub_de9_plug.usda"), activate_contact_sensors=True,
            rigid_props=PhysxRigidBodyCfg(disable_gravity=True, linear_damping=0.0, angular_damping=0.0,
                                          max_depenetration_velocity=1.0, solver_position_iteration_count=16,
                                          solver_velocity_iteration_count=1, sleep_threshold=0.0)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.6, 0.3, 0.5)),
    )
    contact_l: ContactSensorCfg = ContactSensorCfg(
        prim_path=_finger("left"), filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"], history_length=8)
    contact_r: ContactSensorCfg = ContactSensorCfg(
        prim_path=_finger("right"), filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"], history_length=8)


@configclass
class CaptureEnvCfg(DirectRLEnvCfg):
    decimation = 8                 # 200 Hz physics, 25 Hz control
    episode_length_s = 12.0
    action_space = 7               # 6 joint velocities + gripper (-1 open ... +1 closed)
    observation_space = 30
    state_space = 0
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200, render_interval=8, gravity=(0.0, 0.0, 0.0),
        physics=PhysxCfg(solver_type=1, bounce_threshold_velocity=0.05),
        physics_material=RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8, restitution=0.0))
    scene: CaptureSceneCfg = CaptureSceneCfg(num_envs=256, env_spacing=2.5, replicate_physics=True)
    tracks: tuple = ("static", "drift", "tumble")   # sampled per episode
    spawn_lateral = 0.08
    spawn_ahead = (0.12, 0.28)     # metres in front of the fingertips
    grip_speed = 1.5               # rad/s, rate limit on the gripper target
    connector = "dsub_de9_plug"    # only the D-sub asset is wired into the scene so far
    reward_aligned = True          # reward the aligned judge (success_aligned), not the AstroBench-style one


def rot6d(R):
    return torch.cat([R[..., 0], R[..., 1]], -1)


def rot_angle(A, B):
    """Angle between rotation matrices."""
    tr = torch.einsum("...ij,...ij->...", A, B)
    return torch.arccos(((tr - 1) / 2).clamp(-1, 1))


def random_unit(n, d, device):
    v = torch.randn(n, d, device=device)
    return v / v.norm(dim=-1, keepdim=True)


class CaptureEnv(DirectRLEnv):
    cfg: CaptureEnvCfg

    def __init__(self, cfg, render_mode=None, **kw):
        super().__init__(cfg, render_mode, **kw)
        self.robot, self.object = self.scene["robot"], self.scene["object"]
        dev, n = self.device, self.num_envs
        self.arm_ids = self.robot.find_joints(ARM, preserve_order=True)[0]
        names = list(GRIP_SIGN)
        self.grip_ids = self.robot.find_joints(names, preserve_order=True)[0]
        self.grip_sign = torch.tensor([GRIP_SIGN[k] for k in names], device=dev, dtype=torch.float)
        self.hand = self.robot.find_bodies("gripper_base_link")[0][0]
        self.tcp_off = torch.tensor(TCP_OFFSET, device=dev)
        self.grip_target = torch.full((n,), GRIP_OPEN, device=dev)
        self.hold = torch.zeros(n, device=dev)
        self.has_anchor = torch.zeros(n, dtype=torch.bool, device=dev)
        self.anchor_p, self.anchor_R = torch.zeros(n, 3, device=dev), torch.zeros(n, 3, 3, device=dev)
        self.ever_contact = torch.zeros(n, dtype=torch.bool, device=dev)
        self.final_contact = torch.zeros(n, dtype=torch.bool, device=dev)  # ever_contact of the last finished episode
        self.track = torch.zeros(n, dtype=torch.long, device=dev)
        self.success = torch.zeros(n, dtype=torch.bool, device=dev)
        self.success_aligned = torch.zeros(n, dtype=torch.bool, device=dev)
        self.rel_R = torch.eye(3, device=dev).repeat(n, 1, 1)  # object rotation in the grasp frame, last step
        self.lost = torch.zeros(n, dtype=torch.bool, device=dev)
        self.track_speed = torch.tensor([TRACKS[t] for t in self.cfg.tracks], device=dev)
        # object velocity and grip-relative motion come from pose differences over each control step:
        # PhysX reports a steady phantom velocity (up to 1-2 rad/s) for an object held still in the fingers
        self.obj_v, self.obj_w = torch.zeros(n, 3, device=dev), torch.zeros(n, 3, device=dev)
        self.rel_lin, self.rel_ang = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        self._prev = None

    # ------------------------------------------------------------ state
    def tcp_state(self):
        d = self.robot.data
        p, R = d.body_link_pos_w.torch[:, self.hand], matrix_from_quat(d.body_link_quat_w.torch[:, self.hand])
        r = (R @ self.tcp_off.view(1, 3, 1)).squeeze(-1)
        w = d.body_link_ang_vel_w.torch[:, self.hand]
        v = d.body_link_lin_vel_w.torch[:, self.hand] + torch.cross(w, r, dim=-1)
        return p + r, R, v, w

    def obj_state(self):
        """Object pose, and its velocity measured from pose differences (see __init__)."""
        d = self.object.data
        return d.root_link_pos_w.torch, matrix_from_quat(d.root_link_quat_w.torch), self.obj_v, self.obj_w

    def _poses(self):
        p, R, _, _ = self.tcp_state()
        d = self.object.data
        op, oq = d.root_link_pos_w.torch, d.root_link_quat_w.torch
        oR = matrix_from_quat(oq)
        return [op.clone(), oq.clone(), (R.mT @ (op - p).unsqueeze(-1)).squeeze(-1), R.mT @ oR]

    def _measure_motion(self):
        """Object velocity, and its speed relative to the grasp frame, over the last control step."""
        cur, dt = self._poses(), self.step_dt
        if self._prev is not None:
            op0, oq0, rp0, rR0 = self._prev
            self.obj_v = (cur[0] - op0) / dt
            self.obj_w = axis_angle_from_quat(quat_mul(cur[1], quat_conjugate(oq0))) / dt
            self.rel_lin = (cur[2] - rp0).norm(dim=-1) / dt
            self.rel_ang = rot_angle(rR0, cur[3]) / dt
        self._prev = cur

    def sync_motion(self, env_ids=None, obj_vel=None):
        """Call after teleporting the object or robot, so the next step does not see a jump."""
        cur = self._poses()
        if self._prev is None:
            self._prev = cur
        ids = slice(None) if env_ids is None else env_ids
        for a, b in zip(self._prev, cur):
            a[ids] = b[ids]
        if obj_vel is not None:
            self.obj_v[ids], self.obj_w[ids] = obj_vel[:, :3], obj_vel[:, 3:]

    def finger_forces(self):
        """Normal force of each finger on the object, averaged over the control step [N]."""
        return torch.stack([self.scene[s].data.normal_force_matrix_w_history.torch.reshape(
            self.num_envs, self.cfg.decimation, 3).norm(dim=-1).mean(1) for s in ("contact_l", "contact_r")], -1)

    def tcp_jacobian(self):
        """6x6 world-frame Jacobian of the grasp point for the arm joints (linear, angular)."""
        J = self.robot.data.body_link_jacobian_w.torch[:, self.hand - 1][:, :, self.arm_ids].clone()  # no row for the fixed base
        R = matrix_from_quat(self.robot.data.body_link_quat_w.torch[:, self.hand])
        r = (R @ self.tcp_off.view(1, 3, 1)).squeeze(-1)
        J[:, :3] += torch.cross(J[:, 3:], r.unsqueeze(-1).expand(-1, 3, 6), dim=1)
        return J

    # ------------------------------------------------------------ RL interface
    def _pre_physics_step(self, actions):
        self.actions = actions.clamp(-1, 1)
        goal = GRIP_OPEN + (GRIP_CLOSED - GRIP_OPEN) * (self.actions[:, 6] + 1) / 2
        step = self.cfg.grip_speed * self.step_dt
        self.grip_target += (goal - self.grip_target).clamp(-step, step)

    def _apply_action(self):
        cmd = self.robot.actuators.target_command
        cmd.set_velocity_index(value=self.actions[:, :6] * MAX_QD, joint_ids=self.arm_ids)
        cmd.set_position_index(value=self.grip_target[:, None] * self.grip_sign, joint_ids=self.grip_ids)

    def _get_dones(self):
        self._measure_motion()
        p, R, _, _ = self.tcp_state()
        op, oR, _, _ = self.obj_state()
        f = self.finger_forces()
        self.force = f
        self.ever_contact |= (f > 0).any(-1)
        grip = self.robot.data.joint_pos.torch[:, self.grip_ids[0]]
        closed = (grip - GRIP_OPEN) / (GRIP_CLOSED - GRIP_OPEN) >= MIN_CLOSED
        stable = (f >= MIN_FORCE_N).all(-1) & closed & (self.rel_lin <= MAX_REL_LIN) & (self.rel_ang <= MAX_REL_ANG)
        rp = (R.mT @ (op - p).unsqueeze(-1)).squeeze(-1)
        rR = R.mT @ oR
        slipped = self.has_anchor & (((rp - self.anchor_p).norm(dim=-1) > MAX_DRIFT_M)
                                     | (rot_angle(self.anchor_R, rR) > MAX_DRIFT_RAD))
        new = stable & (~self.has_anchor | slipped)
        self.anchor_p = torch.where(new[:, None], rp, self.anchor_p)
        self.anchor_R = torch.where(new[:, None, None], rR, self.anchor_R)
        self.has_anchor = stable
        self.hold = torch.where(stable, torch.where(new, 0.0, self.hold) + self.step_dt, 0.0)
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        self.held = self.hold >= HOLD_S - 1e-6
        self.success = self.held & timeout
        self.rel_R = rR
        self.success_aligned = self.success & self.grip_aligned(rR)
        self.lost = (op - self.scene.env_origins).norm(dim=-1) > 1.3
        return self.lost, timeout

    def grip_aligned(self, rR):
        """rR: object rotation in the grasp frame -> True where the grip pinches the right axis, not from the front."""
        ax = PINCH_AXIS[self.cfg.connector]
        pinch_ok = rR[:, 0, ax].abs() >= math.cos(math.radians(MAX_PINCH_DEG))
        return pinch_ok & (rR[:, 2, 2] >= MIN_REAR)

    def _get_rewards(self):  # sparse; same terms as the MuJoCo env with shaped=False
        ok = self.success_aligned if self.cfg.reward_aligned else self.success
        held = self.held & self.grip_aligned(self.rel_R) if self.cfg.reward_aligned else self.held
        return ok.float() + 0.02 * held.float() - 0.5 * self.lost.float()

    def _get_observations(self):
        p, R, v, w = self.tcp_state()
        op, oR, ov, ow = self.obj_state()
        loc = lambda x: (R.mT @ x.unsqueeze(-1)).squeeze(-1)
        q, qd = self.robot.data.joint_pos.torch, self.robot.data.joint_vel.torch
        grip = (GRIP_CLOSED - q[:, self.grip_ids[:1]]) / (GRIP_CLOSED - GRIP_OPEN)  # 1 = open
        left = 1 - self.episode_length_buf[:, None] / self.max_episode_length
        obs = torch.cat([q[:, self.arm_ids], qd[:, self.arm_ids], grip, loc(op - p), rot6d(R.mT @ oR),
                         loc(ov - v), loc(ow - w), left, torch.zeros_like(left)], -1)  # last: camera delay, TODO
        return {"policy": obs}

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        super()._reset_idx(env_ids)
        n, dev = len(env_ids), self.device
        root = self.robot.data.default_root_pose.torch[env_ids].clone()
        root[:, :3] += self.scene.env_origins[env_ids]  # the fixed base must sit at its own env origin
        self.robot.write_root_pose_to_sim_index(root_pose=root, env_ids=env_ids)
        q = self.robot.data.default_joint_pos.torch[env_ids].clone()
        self.robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=env_ids)
        self.grip_target[env_ids] = GRIP_OPEN
        hp, hR = self.home_tcp()
        c = self.cfg
        u = torch.rand(n, 3, device=dev)
        loc = torch.stack([(2 * u[:, 0] - 1) * c.spawn_lateral, (2 * u[:, 1] - 1) * c.spawn_lateral,
                           c.spawn_ahead[0] + u[:, 2] * (c.spawn_ahead[1] - c.spawn_ahead[0])], -1)
        self.track[env_ids] = torch.randint(len(c.tracks), (n,), device=dev)
        sp = self.track_speed[self.track[env_ids]]
        pose = torch.cat([self.scene.env_origins[env_ids] + hp + loc @ hR.T, random_unit(n, 4, dev)], -1)
        vel = torch.cat([sp[:, :1] * random_unit(n, 3, dev), sp[:, 1:] * random_unit(n, 3, dev)], -1)
        self.object.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.object.write_root_com_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
        # motion buffers from the poses just written (read-back link poses are stale until the next step)
        if self._prev is None:
            self._prev = self._poses()
        hp_w = self.scene.env_origins[env_ids] + hp
        oR = matrix_from_quat(pose[:, 3:])
        for buf, val in zip(self._prev, (pose[:, :3], pose[:, 3:], (pose[:, :3] - hp_w) @ hR, hR.T @ oR)):
            buf[env_ids] = val
        self.obj_v[env_ids], self.obj_w[env_ids] = vel[:, :3], vel[:, 3:]
        self.final_contact[env_ids] = self.ever_contact[env_ids]
        for b in (self.hold, self.has_anchor, self.ever_contact):
            b[env_ids] = 0

    def home_tcp(self):
        """Grasp-point pose at HOME in the base frame (computed once from the vendor kinematics)."""
        if not hasattr(self, "_home"):
            from kinematics import fk
            p, R = fk(torch.tensor([HOME], dtype=torch.float64))
            self._home = ((p + (R @ torch.tensor(TCP_OFFSET, dtype=torch.float64)))[0].float().to(self.device),
                          R[0].float().to(self.device))
        return self._home
