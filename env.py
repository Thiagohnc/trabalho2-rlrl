"""Breakout environment wrappers: auto-FIRE, life-loss flag and compact observations."""

from __future__ import annotations

import ale_py
import gymnasium as gym
import numpy as np

from .features import N_FEATURES, CompactParser

gym.register_envs(ale_py)

FIRE = 1


class BreakoutBase(gym.Wrapper):
    """Presses FIRE on reset and after each lost life (the ball is not served otherwise).

    info['life_lost'] is True on the step a life is lost, so the learner can treat it as terminal.
    """

    def __init__(self, env):
        super().__init__(env)
        self.lives = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        obs, _, term, trunc, info = self.env.step(FIRE)
        if term or trunc:
            obs, info = self.env.reset(**kwargs)
        self.lives = info["lives"]
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        life_lost = info["lives"] < self.lives
        self.lives = info["lives"]
        if life_lost and not (term or trunc):
            obs, r2, term, trunc, info = self.env.step(FIRE)
            reward += r2
        info["life_lost"] = life_lost
        return obs, reward, term, trunc, info


class CompactObs(gym.Wrapper):
    """RGB frame -> compact feature vector (ball position + velocity, paddle, brick bits)."""

    def __init__(self, env):
        super().__init__(env)
        self.parser = CompactParser()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (N_FEATURES,), np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.parser.reset()
        return self.parser(obs), info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        if info.get("life_lost"):
            self.parser.reset()
        return self.parser(obs), reward, term, trunc, info


def make_env(kind: str, seed: int | None = None, max_episode_steps: int = 27_000, **kwargs):
    """kind: 'compact' (114-dim feature vector) | 'raw' (210x160x3 RGB frame).

    ALE v5 defaults: frameskip 4, sticky actions 0.25. Extra kwargs go to gym.make.
    """
    if kind not in ("compact", "raw"):
        raise ValueError(f"unknown kind {kind!r}")
    env = gym.make("ALE/Breakout-v5", max_episode_steps=max_episode_steps, **kwargs)
    env = BreakoutBase(env)
    if kind == "compact":
        env = CompactObs(env)
    if seed is not None:
        env.action_space.seed(seed)
    return env
