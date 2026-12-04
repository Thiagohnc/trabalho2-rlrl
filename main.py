from breakout_dqn.dqn import MLPQNetwork, train, DQNConfig
from breakout_dqn.env import make_env
from breakout_dqn.features import *

env = make_env('compact')
model = MLPQNetwork(n_inputs = env.observation_space.shape[0],
                    n_actions = env.action_space.n)
cfg = DQNConfig

train(env, model, cfg)