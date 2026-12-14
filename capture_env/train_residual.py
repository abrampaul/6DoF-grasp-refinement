"""Residual SAC: the policy learns a small correction on top of the scripted baseline.

action = clip(baseline_action + scale * policy_action).  The observation is the env's
observation plus the baseline action, so the policy sees what the baseline wants to do.
A zero policy output reproduces the baseline (about 73% on static targets).

Train (from this directory):
  ../.venv/bin/python train_residual.py train --tracks static drift tumble --steps 300000 --out runs/res_dsub
Evaluate:
  ../.venv/bin/python train_residual.py eval --model runs/res_dsub/final.zip --tracks static drift tumble
Baseline only (policy output = 0):  add --zero to eval (no --model needed).
"""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from capture_env import TRACKS, CaptureEnv
from scripted_baseline import ScriptedPolicy
from train_sac import OutcomeLogger, RandomTrack


class ResidualEnv(gym.Wrapper):
    def __init__(self, env, scale=0.3):
        super().__init__(env)
        self.scale = scale
        self.pol = ScriptedPolicy(env.unwrapped)
        n = env.observation_space.shape[0]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n + 7,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (7,), np.float32)

    def _aug(self, o):
        self.base = self.pol.act()
        return np.concatenate([o, self.base]).astype(np.float32)

    def reset(self, **kw):
        o, info = self.env.reset(**kw)
        self.pol.reset()
        return self._aug(o), info

    def step(self, a):
        a = np.asarray(a, float).copy()
        a[6] = 0.0  # gripper open/close stays with the baseline
        full = np.clip(self.base + self.scale * a, -1, 1)
        o, r, te, tr, info = self.env.step(full)
        if te or tr:
            return np.concatenate([o, np.zeros(7)]).astype(np.float32), r, te, tr, info
        return self._aug(o), r, te, tr, info


def make_env(connector, tracks, shaped, obs_delay, seed, scale):
    def _f():
        env = CaptureEnv(connector=connector, track=tracks[0], shaped=shaped,
                         obs_delay_s=obs_delay, seed=seed)
        env = RandomTrack(env, tracks)
        env = ResidualEnv(env, scale)
        return Monitor(env, info_keywords=("success", "lost", "contact"))
    return _f


def evaluate(model, connector, tracks, episodes, seed, obs_delay, scale):
    for tr in tracks:
        env = ResidualEnv(CaptureEnv(connector=connector, track=tr, shaped=False,
                                     obs_delay_s=obs_delay), scale)
        res = []
        for k in range(episodes):
            o, _ = env.reset(seed=seed + k)
            done = False
            while not done:
                act = np.zeros(7) if model is None else model.predict(o, deterministic=True)[0]
                o, _, te, tr_, info = env.step(act)
                done = te or tr_
            res.append("success" if info["success"] else "lost" if info["lost"]
                       else "contact_no_retain" if info["contact"] else "no_contact")
        env.close()
        c = {k: res.count(k) for k in ("success", "contact_no_retain", "no_contact", "lost")}
        print(f"{connector} / {tr:8s} success {c['success']}/{episodes}  contact_no_retain "
              f"{c['contact_no_retain']}  no_contact {c['no_contact']}  lost {c['lost']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("--connector", default="dsub_de9_plug")
    ap.add_argument("--tracks", nargs="+", default=["static", "drift", "tumble"], choices=list(TRACKS))
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--scale", type=float, default=0.1)
    ap.add_argument("--sparse", action="store_true")
    ap.add_argument("--obs-delay", type=float, default=0.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/res")
    ap.add_argument("--model")
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--learning-starts", type=int, default=10_000)
    ap.add_argument("--zero-init", action="store_true", help="train: start at baseline")
    ap.add_argument("--zero", action="store_true", help="eval baseline only")
    ap.add_argument("--episodes", type=int, default=30)
    a = ap.parse_args()

    if a.mode == "eval":
        model = None if a.zero else SAC.load(a.model, device=a.device)
        evaluate(model, a.connector, a.tracks, a.episodes, a.seed + 10_000, a.obs_delay, a.scale)
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))
    fns = [make_env(a.connector, a.tracks, not a.sparse, a.obs_delay, a.seed + i, a.scale)
           for i in range(a.n_envs)]
    venv = SubprocVecEnv(fns) if a.n_envs > 1 else DummyVecEnv(fns)
    model = SAC("MlpPolicy", venv, seed=a.seed, device=a.device, verbose=1,
                learning_rate=3e-4, buffer_size=500_000, batch_size=256, gamma=0.99,
                train_freq=1, gradient_steps=max(1, a.n_envs // 2), learning_starts=a.learning_starts,
                ent_coef=a.ent_coef, policy_kwargs=dict(net_arch=[256, 256]))
    if a.zero_init:  # start as the pure baseline: mean 0, small exploration noise
        import torch
        with torch.no_grad():
            model.actor.mu.weight.mul_(0.0); model.actor.mu.bias.zero_()
            model.actor.log_std.bias.fill_(-3.0)
    model.set_logger(configure(str(out), ["stdout", "csv"]))
    model.learn(a.steps, callback=OutcomeLogger(), progress_bar=False)
    model.save(out / "final")
    venv.close()
    print("saved", out / "final.zip")
    evaluate(model, a.connector, a.tracks, a.episodes, a.seed + 10_000, a.obs_delay, a.scale)


if __name__ == "__main__":
    main()
