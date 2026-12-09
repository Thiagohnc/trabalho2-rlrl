from pathlib import Path

from breakout_dqn.dqn import MLPQNetwork, train, DQNConfig, CNNQNetwork
from breakout_dqn.env import make_env
from breakout_dqn.features import *

def train_cnn():
    env = make_env('visual')
    model = CNNQNetwork(n_actions = env.action_space.n)
    cfg = DQNConfig

    train(env, model, cfg, log_folder = Path.cwd() / "CNN_output")

def train_mlp():
    env = make_env('compact')
    model = MLPQNetwork(n_inputs = env.observation_space.shape[0],
                        n_actions = env.action_space.n)
    cfg = DQNConfig

    train(env, model, cfg, log_folder = Path.cwd() / "MLP_output")

def train_mlp_without_bricks():
    env = make_env('no_bricks')
    model = MLPQNetwork(n_inputs = env.observation_space.shape[0],
                        n_actions = env.action_space.n)
    cfg = DQNConfig

    train(env, model, cfg, log_folder = Path.cwd() / "MLP_no_bricks_output")

train_mlp_without_bricks()