#!/usr/bin/env python3
import gym
from gym import wrappers
import gym_gazebo
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from collections import namedtuple
from typing import List, Tuple, Generator, Any, Union

# Constants
HIDDEN_SIZE: int = 128
BATCH_SIZE: int = 16
PERCENTILE: int = 70
REWARD_THRESHOLD: int = 600

class Net(nn.Module):
    '''
    @brief Takes an observation from the environment and outputs a probability 
           for each action we can take.
    '''
    def __init__(self, obs_size: int, hidden_size: int, n_actions: int):
        super(Net, self).__init__()
        self.net: nn.Sequential = nn.Sequential(
            nn.Linear(obs_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_actions)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# NamedTuples with type hints for clarity
class EpisodeStep(namedtuple('EpisodeStep', ['observation', 'action'])):
    observation: np.ndarray
    action: int

class Episode(namedtuple('Episode', ['reward', 'steps'])):
    reward: float
    steps: List[EpisodeStep]


def iterate_batches(env: gym.Env, net: Net, batch_size: int) -> Generator[List[Episode], None, None]:
    '''
    @brief a generator function that generates batches of episodes
    '''
    batch: List[Episode] = []
    episode_reward: float = 0.0
    episode_steps: List[EpisodeStep] = []
    sm: nn.Softmax = nn.Softmax(dim=1)

    obs: np.ndarray = env.reset()

    while True:
        obs_v: torch.Tensor = torch.FloatTensor([obs])
        act_probs_v: torch.Tensor = sm(net(obs_v))
        
        # Extract probabilities as numpy array
        act_probs: np.ndarray = act_probs_v.data.numpy()
        
        action: int = int(np.random.choice(len(act_probs), p=act_probs))
        next_obs, reward, is_done, _ = env.step(action)

        episode_reward += float(reward)
        episode_steps.append(EpisodeStep(observation=obs, action=action))

        if is_done:
            batch.append(Episode(reward=episode_reward, steps=episode_steps))
            episode_reward = 0.0
            episode_steps = []
            next_obs = env.reset()

            if len(batch) == batch_size:
                yield batch
                batch = []

        obs = next_obs


def filter_batch(batch: List[Episode], percentile: float) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    '''
    @brief filters elite episodes based on reward percentile
    '''
    rewards: List[float] = list(map(lambda s: s.reward, batch))
    reward_bound: float = float(np.percentile(rewards, percentile))
    reward_mean: float = float(np.mean(rewards))
    
    train_obs: List[np.ndarray] = []
    train_act: List[int] = []

    for example in batch:
        if example.reward < reward_bound:
            continue
        train_obs.extend(map(lambda step: step.observation, example.steps))
        train_act.extend(map(lambda step: step.action, example.steps))

    train_obs_v: torch.Tensor = torch.FloatTensor(train_obs)
    train_act_v: torch.Tensor = torch.LongTensor(train_act)
    
    return train_obs_v, train_act_v, reward_bound, reward_mean


if __name__ == '__main__':
    env: gym.Env = gym.make('GazeboCartPole-v0')
    obs_size: int = 4
    n_actions: int = 2

    net: Net = Net(obs_size, HIDDEN_SIZE, n_actions)
    objective: nn.CrossEntropyLoss = nn.CrossEntropyLoss()
    optimizer: optim.Optimizer = optim.Adam(params=net.parameters(), lr=0.01)
    writer: SummaryWriter = SummaryWriter(comment="-cartpole")

    full_batch: List[Episode]
    for iter_no, full_batch in enumerate(iterate_batches(env, net, BATCH_SIZE)):
        obs_v, acts_v, reward_b, reward_m = filter_batch(full_batch, PERCENTILE)

        optimizer.zero_grad()
        action_scores_v: torch.Tensor = net(obs_v)
        loss_v: torch.Tensor = objective(action_scores_v, acts_v)
        
        loss_v.backward()
        optimizer.step()

        print("%d: loss=%.3f, reward_mean=%.1f, reward_bound=%.1f" % (
            iter_no, loss_v.item(), reward_m, reward_b))
        
        writer.add_scalar("loss", loss_v.item(), iter_no)
        writer.add_scalar("reward_bound", reward_b, iter_no)
        writer.add_scalar("reward_mean", reward_m, iter_no)

        if reward_m > REWARD_THRESHOLD:
            print("Solved!")
            break
            
    writer.close()