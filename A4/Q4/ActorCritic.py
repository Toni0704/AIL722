"""
Complete Code for Q4
ActorCritic.py

Usage:
    python ActorCritic.py

Requirements:
    pip install gymnasium torch numpy matplotlib box2d
"""

import math
import time
from collections import deque, namedtuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import matplotlib.pyplot as plt
import os

# check for mps


# -------------------------
# Hyperparameters
# -------------------------
ENV_NAME = "LunarLander-v3" # Using v2 as it is more standard, change to v3 if you have the latest gym
SEED = 42
HIDDEN_SIZE = 128
LR_ACTOR = 0.0005
LR_CRITIC = 0.002
GAMMA = 0.99
MAX_EPISODES = 3000
TARGET_RUNNING_AVG = 200.0
LOG_EVERY_EPISODES = 10
SAVE_PATH = "models/actor_critic.pt" # Adjusted path to match typical Q4 folder structure

# Ensure directories exist
os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)
Transition = namedtuple("Transition", ("state", "action", "log_prob", "reward", "done", "value"))

# -------------------------
# Utilities
# -------------------------
def set_seed(env, seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Note: Gymnasium handling of seeds is slightly different in newer versions
    # but this is generally safe for reproducibility logic
    
# -------------------------
# Create Actor and Critic Networks
# -------------------------
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size=HIDDEN_SIZE):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, action_dim)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        # Softmax for probability distribution over actions
        return F.softmax(self.out(x), dim=-1)

class Critic(nn.Module):
    def __init__(self, state_dim, hidden_size=HIDDEN_SIZE):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        # Linear output for Value estimation
        return self.out(x)

# -------------------------
# Compute Returns & Advantages
# -------------------------
def compute_returns_and_advantages(transitions, last_value, gamma=GAMMA):
    """
    NOTE: For the "1-Step TD Residual" approach requested in the prompt, 
    we perform updates online at every step. Thus, we do not strictly need 
    to compute full trajectory returns here.
    
    This function is left as a placeholder or for n-step implementations.
    """
    pass

# -------------------------
# Training Loop
# -------------------------
def train():
    env = gym.make(ENV_NAME)
    # Seed handling
    obs, _ = env.reset(seed=SEED)
    set_seed(env, SEED)

    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize Actor and Critic
    actor = Actor(obs_dim, n_actions).to(device)
    critic = Critic(obs_dim).to(device)

    optimizer_actor = optim.Adam(actor.parameters(), lr=LR_ACTOR)
    optimizer_critic = optim.Adam(critic.parameters(), lr=LR_CRITIC)

    episode_rewards = []
    running_avg_window = deque(maxlen=100)
    total_steps = 0
    start_time = time.time()

    # For plotting
    actor_losses, critic_losses, total_losses = [], [], []

    print(f"Starting training on {device}...")

    for ep in range(1, MAX_EPISODES + 1):
        state, _ = env.reset()
        ep_reward = 0.0
        done = False
        truncated = False
        
        # Track losses for this episode
        ep_actor_losses = []
        ep_critic_losses = []

        while not (done or truncated):
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)

            # 1. Actor: Get Action Distribution
            probs = actor(state_tensor)
            dist = Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)

            # 2. Critic: Get Value of current state V(s)
            value = critic(state_tensor)

            # 3. Step Environment
            next_state, reward, done, truncated, _ = env.step(action.item())
            
            # Prepare next state
            next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(device)
            
            # -------------------------
            # Calculate losses and perform updates (Online 1-Step TD)
            # -------------------------
            
            # Calculate Target: r + gamma * V(s')
            with torch.no_grad():
                next_value = critic(next_state_tensor)
                # If terminal, next value is 0
                mask = 1 - float(done or truncated) 
                target = reward + GAMMA * next_value * mask

            # TD Error (Advantage): Target - V(s)
            # A(s,a) = r + gamma * V(s') - V(s)
            advantage = target - value

            # Critic Loss: MSE(V(s), Target)
            # We want to minimize the squared difference (TD Error squared)
            critic_loss = F.mse_loss(value, target)

            # Actor Loss: -log_prob * Advantage
            # We detach advantage because we don't want to backprop through the critic 
            # when updating the actor.
            actor_loss = -log_prob * advantage.detach()

            # Update Networks
            optimizer_actor.zero_grad()
            actor_loss.backward()
            optimizer_actor.step()

            optimizer_critic.zero_grad()
            critic_loss.backward()
            optimizer_critic.step()

            # Track stats
            ep_actor_losses.append(actor_loss.item())
            ep_critic_losses.append(critic_loss.item())
            
            ep_reward += reward
            state = next_state
            total_steps += 1

        # End of Episode Handling
        episode_rewards.append(ep_reward)
        running_avg_window.append(ep_reward)
        running_avg = np.mean(running_avg_window)

        # Average losses for the episode for plotting
        actor_losses.append(np.mean(ep_actor_losses))
        critic_losses.append(np.mean(ep_critic_losses))

        if ep % LOG_EVERY_EPISODES == 0:
            elapsed = time.time() - start_time
            print(f"Episode {ep}\tReward: {ep_reward:.1f}\tAvg: {running_avg:.2f}\tSteps: {total_steps}\tTime: {elapsed:.1f}s")

        if running_avg >= TARGET_RUNNING_AVG and len(running_avg_window) >= 100:
            print(f"Solved at episode {ep} with avg reward {running_avg:.2f}. Saving model.")
            torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, SAVE_PATH)
            break

    env.close()

    # -------------------------
    # Plotting
    # -------------------------
    plt.figure(figsize=(12, 10))
    
    # Plot 1: Actor Loss
    plt.subplot(3, 1, 1)
    plt.plot(actor_losses, label="Actor Loss", alpha=0.8, color='blue')
    plt.title("Actor Loss per Episode")
    plt.ylabel("Loss")
    plt.legend()
    
    # Plot 2: Critic Loss
    plt.subplot(3, 1, 2)
    plt.plot(critic_losses, label="Critic Loss", alpha=0.8, color='green')
    plt.title("Critic Loss per Episode")
    plt.ylabel("Loss")
    plt.legend()

    # Plot 3: Rewards
    plt.subplot(3, 1, 3)
    plt.plot(episode_rewards, label="Episode Reward", color='orange', alpha=0.5)
    
    # Moving Average
    if len(episode_rewards) >= 10:
        moving_avg = np.convolve(episode_rewards, np.ones(10)/10, mode='valid')
        plt.plot(range(9, len(episode_rewards)), moving_avg, label="Moving Average (10)", color='red')
        
    plt.title("Episode Rewards")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("plots/actor_critic_results.png")
    print("Plots saved to plots/actor_critic_results.png")
    # plt.show() # Uncomment if running locally with a display

if __name__ == "__main__":
    train()