"""Breakout environment wrappers: auto-FIRE, life-loss flag and compact observations."""

from __future__ import annotations
import random
import cv2

import ale_py
import gymnasium as gym
import numpy as np

from .features import N_FEATURES, CompactParser

gym.register_envs(ale_py)

NOOP = 0
FIRE = 1


class BreakoutBase(gym.Wrapper):
    """Presses FIRE on reset and after each lost life (the ball is not served otherwise).

    info['life_lost'] is True on the step a life is lost, so the learner can treat it as terminal.
    """

    def __init__(self, env):
        super().__init__(env)
        self.lives = 0

    def reset(self, **kwargs):
        is_eval = kwargs.pop("eval", False)
        obs, info = self.env.reset(**kwargs)
        if is_eval:
            rng = random.Random(kwargs['seed'])
            for _ in range(rng.randint(0, 30)):
                self.env.step(NOOP)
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


class VisualObs(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)
        self.observations = np.zeros((4, 84, 84), dtype=np.uint8)
        self.obs_idx = 0

    def stacked_obs(self):
        idx = self.obs_idx
        obs = np.empty((4, 84, 84), dtype=np.uint8)
        for i in range(4):
            obs[i] = self.observations[idx]
            idx = (idx + 1) % 4
        return obs

    def parsed(self, obs):
        # A biblioteca cv2 foi utilizada para aumentar a velocidade do processamento da imagem
        obs = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY) # 0.299R + 0.587G + 0.114B
        return cv2.resize(obs, (84, 84), interpolation=cv2.INTER_AREA)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.observations.fill(0)
        self.observations[self.obs_idx] = self.parsed(obs)
        self.obs_idx = (self.obs_idx + 1) % 4
        return self.stacked_obs(), info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        if info.get("life_lost"):
            self.observations.fill(0)
        self.observations[self.obs_idx] = self.parsed(obs)
        self.obs_idx = (self.obs_idx + 1) % 4
        return self.stacked_obs(), reward, term, trunc, info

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

class RemoveBricks(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.parser = CompactParser()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (6,), np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.parser.reset()
        obs = self.parser(obs)
        return obs[...,:6], info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        if info.get("life_lost"):
            self.parser.reset()
        obs = self.parser(obs)
        return obs[...,:6], reward, term, trunc, info

def make_env(kind: str, seed: int | None = None, max_episode_steps: int = 27_000, **kwargs):
    """kind: 'compact' (114-dim feature vector) | 'raw' (210x160x3 RGB frame).

    ALE v5 defaults: frameskip 4, sticky actions 0.25. Extra kwargs go to gym.make.
    """
    if kind not in ("compact", "raw", "visual", "no_bricks"):
        raise ValueError(f"unknown kind {kind!r}")
    env = gym.make("ALE/Breakout-v5", max_episode_steps=max_episode_steps, **kwargs)
    env = BreakoutBase(env)
    if kind == "compact":
        env = CompactObs(env)
    if kind == "no_bricks":
        env = RemoveBricks(env)
    if kind == "visual":
        env = VisualObs(env)
    if seed is not None:
        env.action_space.seed(seed)
    return env
