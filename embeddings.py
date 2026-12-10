import random
import torch
import umap
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from breakout_dqn.env import make_env

from breakout_dqn.dqn import CNNQNetwork, MLPQNetwork

def random_states(env, seed):
    number_of_states = 10000
    steps = number_of_states * 10
    rng = random.Random(seed)
    selected_steps = rng.sample(range(steps), number_of_states)
    env.action_space.seed(rng.getrandbits(31))
    states = []

    env.reset(seed=rng.getrandbits(31))
    for step in range(steps):
        action = env.action_space.sample()
        observation, _, terminated, truncated, _ = env.step(action)
        if step in selected_steps:
            states.append(observation)
        if terminated or truncated:
            env.reset()

    return torch.tensor(states)


def umap_for_model(env, env_kind, model):
    model.eval()

    reducer = umap.UMAP(
        n_components=2,
        metric="euclidean",
        random_state=10
    )

    with torch.no_grad():
        states = random_states(env, 10)
        if env_kind == 'visual':
            # Normaliza antes de enviar para o encoder da CNN, pois a normalização da rede só é feita no forward
            normalized_states = states.float() / 255.0
            model_embedding = model.encoder(normalized_states)
        else:
            model_embedding = model.encoder(states)
        embedding = reducer.fit_transform(model_embedding.cpu().numpy())
        
        qvals = model(states)

        plt.figure(figsize=(6, 5))
        plt.scatter(embedding[:, 0], embedding[:, 1], s=14, 
                    c=qvals.max(dim=-1).values.cpu().numpy(), cmap='viridis', alpha=0.9)
        plt.colorbar(label="Q-Value")
        plt.savefig(f'{env_kind}_q_values.pdf')
        plt.clf()
        
        plt.figure(figsize=(6, 5))
        cmap = ListedColormap(["#0072B2", "#E69F00", "#009E73", "#A23AC4"])
        plt.scatter(embedding[:, 0], embedding[:, 1], s=14, 
                    c=qvals.argmax(dim=-1).cpu().numpy(), cmap=cmap, alpha=0.9)
        cbar = plt.colorbar(ticks=np.arange(4))
        cbar.set_ticklabels(["No-op", "Fire", "Right", "Left"])
        plt.savefig(f'{env_kind}_actions.pdf')
        plt.clf()

env = make_env('compact')
print(env.observation_space.shape[0])
model = MLPQNetwork(n_inputs = env.observation_space.shape[0],
                    n_actions = env.action_space.n)
model.load_state_dict(torch.load('MLP_output/model.pth', weights_only=True, map_location='cpu'))
umap_for_model(env, 'compact', model)


env = make_env('no_bricks')
model = MLPQNetwork(n_inputs = env.observation_space.shape[0],
                    n_actions = env.action_space.n)
model.load_state_dict(torch.load('MLP_no_bricks_output/model.pth', weights_only=True, map_location='cpu'))
umap_for_model(env, 'no_bricks', model)


env = make_env('visual')
model = CNNQNetwork(n_actions = env.action_space.n)
model.load_state_dict(torch.load('CNN_output/model.pth', weights_only=True, map_location='cpu'))
umap_for_model(env, 'visual', model)