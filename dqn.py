"""DQN (Mnih et al. 2015): replay buffer, Q-networks and training loop.

These are skeletons: signatures may be changed, as long as the experiments of the statement can be
run. Use only PyTorch / NumPy building blocks (nn.Linear, nn.Conv2d, optimizers, losses); do not
use ready-made RL libraries (Stable-Baselines3, TorchRL, CleanRL, ...).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn


class ReplayBuffer:
    """Uniform experience replay with fixed capacity (oldest transitions are overwritten).

    Stores transitions (obs, action, reward, next_obs, done) as NumPy arrays and samples
    mini-batches uniformly at random. For stacked uint8 frames, mind the memory: an 84x84x4
    state is 28 kB, so storing obs and next_obs separately costs 56 kB per transition.
    """

    def __init__(self, capacity: int, obs_sample, seed, device):
        obs_shape = obs_sample.shape
        obs_dtype = torch.tensor(obs_sample).dtype

        self.capacity = capacity
        self.obs = torch.empty(capacity, *obs_shape, dtype=obs_dtype).cpu()
        self.actions = torch.empty(capacity, dtype=torch.int64).cpu()
        self.rewards = torch.empty(capacity, dtype=torch.float32).cpu()
        self.next_obs = torch.empty(capacity, *obs_shape, dtype=obs_dtype).cpu()
        self.dones = torch.empty(capacity, dtype=torch.bool).cpu()
        self.count = 0
        self.rng = random.Random(seed)
        self.device = device

    def add(self, obs, action: int, reward: float, next_obs, done: bool):
        # considerando que obs e action são tensores
        i = self.count % self.capacity
        self.obs[i] = torch.tensor(obs).cpu()
        self.actions[i] = torch.tensor(action).cpu()
        self.rewards[i] = torch.tensor(reward).cpu()
        self.next_obs[i] = torch.tensor(next_obs).cpu()
        self.dones[i] = torch.tensor(done).cpu()
        self.count += 1

    def sample(self, batch_size: int):
        """Returns arrays (obs, actions, rewards, next_obs, dones), each with batch_size rows."""
        indices = self.rng.sample(range(min(self.count, self.capacity)), batch_size)
        return (
            self.obs[indices].to(self.device),
            self.actions[indices].to(self.device),
            self.rewards[indices].to(self.device),
            self.next_obs[indices].to(self.device),
            self.dones[indices].to(self.device)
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
        x = x.float() / 255.0
        return self.q(self.encoder(x))


@dataclass
class DQNConfig:
    total_steps: int = 5_000_000  # agent steps (x4 emulator frames with frameskip 4)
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
    device: str = "cuda"  # "cuda" or "mps" if available

    eval_steps: int = 25_000
    eval_freq: int = 50_000
    eval_eps: float = 0.05

    final_eval_episodes: int = 30
    final_eval_episode_max_steps: int = 4_500


def eval(env, model: nn.Module, cfg: DQNConfig, seed):
    rewards = []
    episode_reward = 0
    rng = random.Random(seed)
    observation, info = env.reset()
    for _ in range(1, cfg.eval_steps + 1):
        with torch.no_grad():
            if rng.random() < cfg.eval_eps:
                action = env.action_space.sample()
            else:
                action = model(torch.tensor(observation).to(cfg.device).unsqueeze(0)).argmax(dim=1).item()
            observation, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward

            if terminated or truncated:
                observation, info = env.reset()
                rewards.append(episode_reward)
                episode_reward = 0

    if len(rewards) == 0:
        return 0, 0

    return sum(rewards) / len(rewards), len(rewards)


def final_eval(env, model: nn.Module, cfg: DQNConfig, seed):
    rewards = []
    rng = random.Random(seed)
    for episode in range(1, cfg.final_eval_episodes + 1):
        with torch.no_grad():
            episode_reward = 0
            episode_steps = 0
            observation, info = env.reset(eval=True, seed=rng.getrandbits(31))
            for _ in range(cfg.final_eval_episode_max_steps):
                if rng.random() < cfg.eval_eps:
                    action = env.action_space.sample()
                else:
                    action = model(torch.tensor(observation).to(cfg.device).unsqueeze(0)).argmax(dim=1).item()
                observation, reward, terminated, truncated, info = env.step(action)
                
                episode_reward += reward
                episode_steps += 1

                if terminated or truncated:
                    break
            
            rewards.append(episode_reward)

    return np.mean(rewards), np.std(rewards, ddof=1)


def random_states(env, seed):
    number_of_states = 1000
    steps = number_of_states * 100
    rng = random.Random(seed)
    selected_steps = rng.sample(range(steps), number_of_states)
    states = []

    env.reset()
    for step in range(steps):
        action = env.action_space.sample()
        observation, _, terminated, truncated, _ = env.step(action)
        if step in selected_steps:
            states.append(observation)
        if terminated or truncated:
            env.reset()

    return torch.tensor(states)
        


def train(env, model: nn.Module, cfg: DQNConfig, log_folder: Path | None = None):
    """Train model on env with DQN and return (model, history).

    Must implement: epsilon-greedy exploration, the replay buffer, a target network updated every
    cfg.target_update steps, reward clipping to {-1, 0, 1}, and the TD target
    r + gamma * (1 - done) * max_a' Q_target(s', a'). Treat info["life_lost"] as terminal in the
    target (but keep playing until the episode ends).

    history should hold what the statement's metrics need, e.g. the return and length of each
    episode, and the average max_a Q(s, a) over a fixed set of held-out states along training.
    """
    master_rng = random.Random(cfg.seed)
    rng = random.Random(master_rng.getrandbits(64))

    eval_states = random_states(copy.deepcopy(env), master_rng.getrandbits(64))

    model = model.to(cfg.device)

    target_model = copy.deepcopy(model)
    target_model.eval()
    target_model.requires_grad_(False)

    buffer = ReplayBuffer(capacity = cfg.buffer_size,
                          obs_sample = env.observation_space.sample(),
                          seed = master_rng.getrandbits(64),
                          device = cfg.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    eps = cfg.eps_start

    if log_folder is None:
        log_folder = Path.cwd() / "output"
    log_folder.mkdir(exist_ok=True)

    log_path = log_folder / Path('log.csv')
    final_log_path = log_folder / Path('final_log.txt')
    history_path = log_folder / Path('history.txt')
    model_path = log_folder / Path('model.pth')

    history = []

    with open(log_path, 'w') as log:
        log.write('step,mean_eval_rw,episodes_eval,q_value,time\n')

    last_observation, info = env.reset()
    episode_reward, episode_length = 0, 0

    start_time = perf_counter()
    for step in range(1, cfg.total_steps + 1):
        with torch.no_grad():
            if rng.random() < eps:
                action = env.action_space.sample()
            else:
                action = model(torch.tensor(last_observation).to(cfg.device).unsqueeze(0)).argmax(dim=1).item()
            observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or info["life_lost"]

            r = np.sign(reward) if cfg.clip_reward else reward
            buffer.add(last_observation, action, r, observation, done)

            episode_reward += reward
            episode_length += 1

            if terminated or truncated:
                observation, info = env.reset()
                history.append({'step': step, 'reward': episode_reward, 'length': episode_length})
                episode_reward, episode_length = 0, 0

            last_observation = observation

        if eps > cfg.eps_end:
            step_size = (cfg.eps_start - cfg.eps_end) / cfg.eps_decay_steps
            eps = max(cfg.eps_end, eps - step_size)

        if step >= cfg.learning_starts and step % cfg.train_freq == 0 and step >= cfg.batch_size:
            obs, actions, rewards, next_obs, dones = buffer.sample(cfg.batch_size)
            
            q = model(obs)
            q = q.gather(1, actions.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                next_q = target_model(next_obs)
                next_q = next_q.max(1).values

            target_q = rewards + cfg.gamma * next_q * (~dones).float()
            loss = ((q - target_q) ** 2).mean()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if step % cfg.target_update == 0:
            target_model.load_state_dict(model.state_dict())

        if step % cfg.eval_freq == 0:
            mean_eval_rw, episodes_eval = eval(copy.deepcopy(env), model, cfg, master_rng.getrandbits(64))
            with torch.no_grad():
                q_vals = model(eval_states.to(cfg.device))
                q_vals = q_vals.max(1).values.mean().item()

            elapsed_seconds = perf_counter() - start_time
            with open(log_path, 'a') as log:
                log.write(f'{step},{mean_eval_rw},{episodes_eval},{q_vals},{elapsed_seconds}\n')
            torch.save(model.state_dict(), model_path)

        if step % 1_000_000 == 0 or step == cfg.total_steps:
            med, std = final_eval(copy.deepcopy(env), model, cfg, master_rng.getrandbits(64))
            with open(final_log_path, 'a') as log:
                log.write(f'Step {step}: {med} ± {std}\n')
            with open(history_path, 'w') as hist:
                hist.write(f"History:\n{'\n'.join(map(str, history))}")

    return model, history
