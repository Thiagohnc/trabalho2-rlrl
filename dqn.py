"""DQN (Mnih et al. 2015): replay buffer, Q-networks and training loop.

These are skeletons: signatures may be changed, as long as the experiments of the statement can be
run. Use only PyTorch / NumPy building blocks (nn.Linear, nn.Conv2d, optimizers, losses); do not
use ready-made RL libraries (Stable-Baselines3, TorchRL, CleanRL, ...).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn


class ReplayBuffer:
    """Uniform experience replay with fixed capacity (oldest transitions are overwritten).

    Stores transitions (obs, action, reward, next_obs, done) as NumPy arrays and samples
    mini-batches uniformly at random. For stacked uint8 frames, mind the memory: an 84x84x4
    state is 28 kB, so storing obs and next_obs separately costs 56 kB per transition.
    """

    def __init__(self, capacity: int, obs_shape: tuple, obs_dtype, seed=None):
        self.cap = capacity
        self.obs = torch.tensor([], dtype=obs_dtype)
        self.actions = torch.tensor([], dtype=torch.uint8)
        self.rewards = torch.tensor([], dtype=torch.uint8)
        self.next_obs = torch.tensor([], dtype=obs_dtype)
        self.dones = torch.tensor([], dtype=torch.bool)

    def add(self, obs, action: int, reward: float, next_obs, done: bool):
        # considerando que obs e action são tensores
        self.obs = torch.cat([self.obs, torch.tensor(obs).cpu().unsqueeze(0)])[-self.cap:]
        self.actions = torch.cat([self.actions, torch.tensor(action).cpu().unsqueeze(0)])[-self.cap:]
        self.rewards = torch.cat([self.rewards, torch.tensor(reward).cpu().unsqueeze(0)])[-self.cap:]
        self.next_obs = torch.cat([self.next_obs, torch.tensor(next_obs).cpu().unsqueeze(0)])[-self.cap:]
        self.dones = torch.cat([self.dones, torch.tensor(done).cpu().unsqueeze(0)])[-self.cap:]

    def sample(self, batch_size: int):
        """Returns arrays (obs, actions, rewards, next_obs, dones), each with batch_size rows."""
        indices = random.sample(range(batch_size), self.obs.shape[0])
        return (
            self.obs[indices].to('cuda'),
            self.actions[indices].to('cuda'),
            self.rewards[indices].to('cuda'),
            self.next_obs[indices].to('cuda'),
            self.dones[indices].to('cuda')
        )
class MLPQNetwork(nn.Module):
    """Q-network for the compact state: (B, 114) float -> (B, n_actions).

    `emb_size` is the size of the last hidden layer, which must match the CNN's (see the
    statement) so the learned representations can be compared.
    """

    def __init__(self, n_inputs: int, n_actions: int, hidden: int = 512, emb_size: int = 512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_inputs, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, emb_size),
            nn.ReLU()
        )
        self.q = nn.Linear(emb_size, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q(self.encoder(x))


class CNNQNetwork(nn.Module):
    """Q-network for the raw state: (B, stack, H, W) uint8 frames -> (B, n_actions).

    The Nature architecture is a good starting point. `emb_size` is the size of the last hidden
    layer (512 in the article).
    """

    def __init__(self, n_actions: int, emb_size: int = 512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, emb_size),
            nn.ReLU()
        )
        self.q = nn.Linear(emb_size, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q(self.encoder(x))


@dataclass
class DQNConfig:
    total_steps: int = 500_000  # agent steps (x4 emulator frames with frameskip 4)
    buffer_size: int = 100_000
    batch_size: int = 32
    lr: float = 1e-4
    gamma: float = 0.99
    eps_start: float = 1.0
    eps_end: float = 0.1
    eps_decay_steps: int = 100_000  # linear decay from eps_start to eps_end
    learning_starts: int = 10_000  # steps of experience before the first update
    train_freq: int = 4  # agent steps between gradient updates
    target_update: int = 1_000  # agent steps between target-network updates
    clip_reward: bool = True
    seed: int = 0
    device: str = "cpu"  # "cuda" or "mps" if available


def train(env, q_net: nn.Module, cfg: DQNConfig, log_path: Path | None = None):
    """Train q_net on env with DQN and return (q_net, history).

    Must implement: epsilon-greedy exploration, the replay buffer, a target network updated every
    cfg.target_update steps, reward clipping to {-1, 0, 1}, and the TD target
    r + gamma * (1 - done) * max_a' Q_target(s', a'). Treat info["life_lost"] as terminal in the
    target (but keep playing until the episode ends).

    history should hold what the statement's metrics need, e.g. the return and length of each
    episode, and the average max_a Q(s, a) over a fixed set of held-out states along training.
    """
    raise NotImplementedError
