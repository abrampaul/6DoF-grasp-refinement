"""Physics checks with no controller or learning:  ./run.sh check_physics.py"""
import argparse

from isaaclab.app import add_launcher_args, launch_simulation

ap = argparse.ArgumentParser()
ap.add_argument("--num_envs", type=int, default=64)
add_launcher_args(ap)
args = ap.parse_args()

import torch  # noqa: E402

from capture_env import (ARM, GRIP_OPEN, HOLD_S, HOME, TCP_OFFSET, TRACKS, CaptureEnv, CaptureEnvCfg)  # noqa: E402
from isaaclab.utils.math import quat_from_matrix  # noqa: E402


def zero(env, grip=-1.0):
    a = torch.zeros(env.num_envs, 7, device=env.device)
    a[:, 6] = grip
    return a


def main():
    cfg = CaptureEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.tracks = tuple(TRACKS)
    with launch_simulation(cfg, args):
        env = CaptureEnv(cfg)
        env.reset()
        P = lambda *a: print("CHECK", *a, flush=True)

        # 1. frames: simulator grasp point vs URDF kinematics
        env.step(zero(env))
        p, R, _, _ = env.tcp_state()
        hp, hR = env.home_tcp()
        P("home grasp-point error [mm]", round(1e3 * float((p - env.scene.env_origins - hp).norm(dim=-1).max()), 3),
          "rot err", round(float((R - hR).abs().max()), 5))

        # 2. free motion: object speed must stay at the track value
        env.reset()
        com0 = env.object.data.root_com_pos_w.torch.clone()
        n = 50
        for _ in range(n):
            env.step(zero(env))
        d = env.object.data
        lin = (d.root_com_pos_w.torch - com0).norm(dim=-1) / (n * env.step_dt)
        ang = d.root_com_ang_vel_w.torch.norm(dim=-1)
        ang_fd = env.obj_w.norm(dim=-1)  # from pose differences, as the judge measures it
        for i, t in enumerate(cfg.tracks):
            k = env.track == i
            P(f"track {t:12s} n={int(k.sum()):3d} target {TRACKS[t]} measured lin {lin[k].mean():.4f} "
              f"(spread {lin[k].std():.4f}) ang {ang[k].mean():.3f} (from poses {ang_fd[k].mean():.3f})")

        # 3. arm velocity control, and Jacobian vs finite difference
        env.reset()
        a = zero(env)
        a[:, :6] = 0.6 * (2 * torch.rand(env.num_envs, 6, device=env.device) - 1)
        for _ in range(10):
            env.step(a)
        qd = env.robot.data.joint_vel.torch[:, env.arm_ids]
        P("arm velocity tracking error [rad/s] max", round(float((qd - a[:, :6] * 0.5).abs().max()), 4))
        _, _, v, w = env.tcp_state()
        pred = (env.tcp_jacobian() @ qd.unsqueeze(-1)).squeeze(-1)
        P("jacobian error max", round(float((pred - torch.cat([v, w], -1)).abs().max()), 5))

        # 4. gripper follows its target in step on both sides
        env.reset()
        for g in (-1.0, 0.0, 0.5, 1.0):
            hist = []
            for k in range(50):
                env.object.write_root_link_pose_to_sim_index(root_pose=torch.cat(
                    [env.scene.env_origins + torch.tensor([0.0, 0.9, 0.5], device=env.device),
                     torch.tensor([[0.0, 0, 0, 1]], device=env.device).expand(env.num_envs, 4)], -1))
                env.step(zero(env, g))
                hist.append(env.robot.data.joint_pos.torch[:, env.grip_ids] * env.grip_sign)
            h = torch.stack(hist[-15:])
            P(f"gripper cmd {g:+.1f} target {float(env.grip_target[0]):+.3f} reached {float(h[-1, :, 0].mean()):+.3f} "
              f"ripple {float(h.max(0)[0].sub(h.min(0)[0]).max()):.4f} finger mismatch {float((h[-1] - h[-1, :, :1]).abs().max()):.4f}")

        # 5. hand-placed grasp: object between the fingers, close, then shake the arm
        env.reset()
        p, R, _, _ = env.tcp_state()
        N = env.num_envs
        off = torch.linspace(0.010, 0.026, 4, device=env.device)  # how far behind the mating face we grip
        case = torch.arange(N, device=env.device) % 8
        th = torch.where(case < 4, 0.0, 1.0) * torch.pi / 2       # rear approach, side approach
        z, x, zero_ = torch.ones(N, device=env.device), torch.sin(th), torch.zeros(N, device=env.device)
        ap = torch.stack([x, zero_, torch.cos(th)], -1)
        pi = torch.tensor([0.0, 1.0, 0.0], device=env.device).expand(N, 3)
        G = torch.stack([pi, torch.cross(ap, pi, dim=-1), ap], -1)       # grasp frame in connector frame
        oR = R @ G.mT
        gp = torch.stack([zero_, zero_, -off[case % 4]], -1)
        op = p - (oR @ gp.unsqueeze(-1)).squeeze(-1)
        env.object.write_root_link_pose_to_sim_index(root_pose=torch.cat([op, quat_from_matrix(oR)], -1))
        env.object.write_root_com_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=env.device))
        env.sync_motion(obj_vel=torch.zeros(N, 6, device=env.device))
        fmax = torch.zeros(N, device=env.device)
        for k in range(290):
            a = zero(env, 1.0)
            if k > 75:
                a[:, :6] = 0.5 * torch.sin(torch.tensor(k * env.step_dt * 2.5)) * torch.tensor([1, -1, 1, 1, -1, 1.0], device=env.device)
            env.step(a)
            fmax = torch.maximum(fmax, env.force.max(-1)[0])
            if k in (74, 289):
                for c in range(8):
                    m = case == c
                    P(f"grip {'after close' if k == 74 else 'after shake'} {'rear' if c < 4 else 'side'} "
                      f"{1e3 * float(off[c % 4]):.0f}mm: holding {int((env.hold[m] >= HOLD_S).sum())}/{int(m.sum())} "
                      f"force {[round(x, 2) for x in env.force[m].mean(0).tolist()]} N  rel_lin {float(env.rel_lin[m].mean()):.4f} rel_ang {float(env.rel_ang[m].mean()):.4f}")
        P("peak finger force [N]", round(float(fmax.max()), 1))
        env.close()


if __name__ == "__main__":
    main()
