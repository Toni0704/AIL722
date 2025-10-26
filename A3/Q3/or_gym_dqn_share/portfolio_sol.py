import numpy as np
import itertools
from collections import deque

# from scipy.stats import mode
import sys
import copy
import time
import random



from or_gym.envs.finance.discrete_portfolio_opt import DiscretePortfolioOptEnv

import math
import random
import matplotlib
matplotlib.use('tkagg')
import matplotlib.pyplot as plt
from collections import namedtuple, deque
from itertools import count

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

seed = 42
random.seed(seed)
torch.manual_seed(seed)

if torch.cuda.is_available(): 
    torch.cuda.manual_seed(seed)




# if GPU is to be used
device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)
device="cpu"

Transition = namedtuple('Transition',
                        ('state', 'action', 'next_state', 'reward'))


class ReplayMemory(object):

    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Save a transition"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class PolicyModel(nn.Module):

    def __init__(self, n_observations, n_actions,n_classes):
        super(PolicyModel, self).__init__()


    # Called with either one element to determine next action, or a batch
    # during optimization. Returns tensor([[left0exp,right0exp]...]).
    def forward(self, x):
 
        return x



class TargetModel(nn.Module):

    def __init__(self, n_observations, n_actions,n_classes):
        super(TargetModel, self).__init__()


    # Called with either one element to determine next action, or a batch
    # during optimization. Returns tensor([[left0exp,right0exp]...]).
    def forward(self, x):
 
        return x


if __name__=="__main__":
    start_time=time.time()

    ###This code is provided to give a sense of familarity with the environment. 
    ###You are free to structure your solution code at your discretion.



    action=np.array([1,0,0,1,1],dtype=np.int32)
    obs=env.step(action)
    print(obs)
    obs=env.step(action)
    print(obs)
    obs=env.step(action)
    print(obs)
    obs=env.step(action)
    print(obs)
    obs=env.step(action)
    print(obs)
    obs=env.step(action)
    print(obs)
    obs=env.step(action)
    print(obs)
    obs=env.step(action)
    print(obs)
    obs=env.step(action)
    print(obs)
    obs=env.step(action)
    print(obs)


    end_time=time.time()
    print(f"Execution time : {end_time-start_time}")


