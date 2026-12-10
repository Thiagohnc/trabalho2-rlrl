import random
from time import sleep
import numpy as np

from breakout_dqn.env import make_env
from breakout_dqn.dqn import DQNConfig

NOOP = 0
FIRE = 1
RIGHT = 2
LEFT = 3

def evaluate_algorithm(env, alg, seed):
    rewards = []
    cfg = DQNConfig
    rng = random.Random(seed)
    for episode in range(1, cfg.final_eval_episodes + 1):
        episode_reward = 0
        episode_steps = 0
        observation, info = env.reset(eval=True, seed=rng.getrandbits(31))
        for _ in range(cfg.final_eval_episode_max_steps):
            if rng.random() < cfg.eval_eps:
                action = env.action_space.sample()
            else:
                action = alg(observation)
            observation, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            episode_steps += 1

            if terminated or truncated:
                break
        
        rewards.append(episode_reward)

    return np.mean(rewards), np.std(rewards, ddof=1)

def go_to(x, obs, tol=0):
    if obs[5] - tol <= x <= obs[5] + tol:
        return NOOP
    if x > obs[5]:
        return RIGHT
    return LEFT

def algo(obs):
    if obs[4] == 0:
        return FIRE
    return go_to(obs[0], obs)
    
def algo2(obs):
    if obs[4] == 0:
        return FIRE
    if obs[3] <= 0:
        return go_to(obs[0], obs)

    # Calcula a posição da bola
    x0, y0, y = obs[0], obs[1], 0.9
    vx, vy = obs[2], obs[3]    
    x = (y - y0) * (vx / vy) + x0
    if abs(x) > 1:
        int_part = int(x)
        x -= int_part
        if abs(int_part) % 2 == 1:
            x = 1 - abs(x)
    x = abs(x)
    return go_to(x, obs, tol=0.04)
        


env = make_env('no_bricks')

print(evaluate_algorithm(env, algo, 10))
# (np.float64(19.8), np.float64(12.251389787454233))
# (np.float64(27.8), np.float64(13.624015307663461))

print(evaluate_algorithm(env, algo2, 10))
# (np.float64(56.166666666666664), np.float64(68.32028190471867))
# (np.float64(53.9), np.float64(19.82918434338987))