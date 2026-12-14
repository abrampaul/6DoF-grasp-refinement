"""Train / evaluate a SAC policy on the capture environment.

Train (from this directory):
  ../.venv/bin/python train_sac.py train --tracks drift tumble --steps 300000 --out runs/sac_dsub
Evaluate a saved policy with the same judge as the scripted baseline:
  ../.venv/bin/python train_sac.py eval --model runs/sac_dsub/final.zip --tracks static drift tumble

The policy sees the same 30-value observation as in capture_env.py (no ground-truth object
velocity beyond what is in that vector) and outputs 6 joint velocities + gripper.
"""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from capture_env import TRACKS, CaptureEnv


class RandomTrack(gym.Wrapper):
    """Samples a motion track per episode so one policy learns several tracks (curriculum-free)."""

    def __init__(self, env, tracks, weights=None):
        super().__init__(env)
        self.tracks, self.weights = list(tracks), weights

    def reset(self, **kw):
        self.env.unwrapped.track = str(self.env.unwrapped._rng.choice(self.tracks, p=self.weights))
        return self.env.reset(**kw)


def make_env(connector, tracks, shaped, obs_delay, seed):
    def _f():
        env = CaptureEnv(connector=connector, track=tracks[0], shaped=shaped,
                         obs_delay_s=obs_delay, seed=seed)
        env = RandomTrack(env, tracks)
        env = Monitor(env, info_keywords=("success", "lost", "contact"))
        return env
    return _f


class OutcomeLogger(BaseCallback):
    """Logs success / lost / contact rates over the last 100 finished episodes."""

    def __init__(self, window=100):
        super().__init__()
        self.window, self.hist = window, []

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and "episode" in info:
                self.hist.append((info["success"], info["lost"], info["contact"]))
        if self.hist and self.num_timesteps % 2000 == 0:
            h = np.array(self.hist[-self.window:], float)
            self.logger.record("outcome/success_rate", h[:, 0].mean())
            self.logger.record("outcome/lost_rate", h[:, 1].mean())
            self.logger.record("outcome/contact_rate", h[:, 2].mean())
        return True


def evaluate(model, connector, tracks, episodes, seed, obs_delay):
    out = {}
    for tr in tracks:
        env = CaptureEnv(connector=connector, track=tr, shaped=False, obs_delay_s=obs_delay)
        res = []
        for k in range(episodes):
            o, _ = env.reset(seed=seed + k)
            done = False
            while not done:
                act, _ = model.predict(o, deterministic=True)
                o, _, te, tr_, info = env.step(act)
                done = te or tr_
            res.append("success" if info["success"] else "lost" if info["lost"]
                       else "contact_no_retain" if info["contact"] else "no_contact")
        env.close()
        out[tr] = {k: res.count(k) for k in ("success", "contact_no_retain", "no_contact", "lost")}
        print(f"{connector} / {tr:12s} success {out[tr]['success']}/{episodes}  "
              f"contact_no_retain {out[tr]['contact_no_retain']}  no_contact {out[tr]['no_contact']}  "
              f"lost {out[tr]['lost']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("--connector", default="dsub_de9_plug")
    ap.add_argument("--tracks", nargs="+", default=["drift", "tumble"], choices=list(TRACKS))
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--sparse", action="store_true", help="sparse terminal reward only (no shaping)")
    ap.add_argument("--obs-delay", type=float, default=0.0, help="seconds of camera latency on object pose")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/sac")
    ap.add_argument("--model", help="model .zip for eval mode")
    ap.add_argument("--episodes", type=int, default=30)
    a = ap.parse_args()

    if a.mode == "eval":
        model = SAC.load(a.model, device=a.device)
        evaluate(model, a.connector, a.tracks, a.episodes, a.seed + 10_000, a.obs_delay)
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))
    fns = [make_env(a.connector, a.tracks, not a.sparse, a.obs_delay, a.seed + i) for i in range(a.n_envs)]
    venv = SubprocVecEnv(fns) if a.n_envs > 1 else DummyVecEnv(fns)
    model = SAC("MlpPolicy", venv, seed=a.seed, device=a.device, verbose=1,
                learning_rate=3e-4, buffer_size=500_000, batch_size=256, gamma=0.99,
                train_freq=1, gradient_steps=max(1, a.n_envs // 2), learning_starts=5_000,
                policy_kwargs=dict(net_arch=[256, 256]))
    model.set_logger(configure(str(out), ["stdout", "csv"]))  # progress.csv, no tensorboard needed
    model.learn(a.steps, callback=OutcomeLogger(), progress_bar=False)
    model.save(out / "final")
    venv.close()
    print("saved", out / "final.zip")
    evaluate(model, a.connector, a.tracks, a.episodes, a.seed + 10_000, a.obs_delay)


if __name__ == "__main__":
    main()
