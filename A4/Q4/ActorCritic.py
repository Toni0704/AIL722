import math
import time
from collections import deque, namedtuple
import random
import os

import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
import matplotlib.pyplot as plt
import json


ENV_NAME = "LunarLander-v3"
SEED = 42

# Shared Config
MAX_EPISODES = 2000       # Reduced slightly to ensure <1hr runtime for both
TARGET_RUNNING_AVG = 200
LOG_EVERY_EPISODES = 20

# Actor-Critic Hyperparameters
AC_HIDDEN_SIZE = 128
AC_LR_ACTOR = 0.0005
AC_LR_CRITIC = 0.002
AC_GAMMA = 0.99

# DQN Hyperparameters
DQN_HIDDEN_SIZE = 128
DQN_LR = 0.0005          # Similar learning rate for fairness
DQN_GAMMA = 0.99
DQN_BATCH_SIZE = 64
DQN_BUFFER_SIZE = 50000
DQN_EPS_START = 1.0
DQN_EPS_END = 0.01
DQN_EPS_DECAY = 0.995
DQN_TARGET_UPDATE_FREQ = 100 # Hard update frequency (steps)
DQN_UPDATE_FREQ = 1      # Update every step (Per assignment instructions)

# Paths
MODEL_PATH_AC = "checkpoints/actor_critic.pt"
MODEL_PATH_DQN = "checkpoints/dqn.pt"
PLOT_DIR = "plots"
GIF_DIR = "gifs"

# Ensure directories exist
os.makedirs("checkpoints", exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(GIF_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(env, seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # env.reset(seed=seed) # Handled in loop

def moving_average(data, window_size=10):
    if len(data) < window_size:
        return data
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size=AC_HIDDEN_SIZE):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, action_dim)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return F.softmax(self.out(x), dim=-1)

class Critic(nn.Module):
    def __init__(self, state_dim, hidden_size=AC_HIDDEN_SIZE):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.out(x)

class DQN(nn.Module):
    """
    DQN Network similar to Actor Network for fair comparison.
    """
    def __init__(self, state_dim, action_dim, hidden_size=DQN_HIDDEN_SIZE):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, action_dim)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.out(x)


class ReplayBuffer:
    def __init__(self, capacity, batch_size):
        self.memory = deque(maxlen=capacity)
        self.batch_size = batch_size
        self.transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

    def push(self, *args):
        self.memory.append(self.transition(*args))

    def sample(self):
        transitions = random.sample(self.memory, self.batch_size)
        batch = self.transition(*zip(*transitions))
        
        state_batch = torch.FloatTensor(np.array(batch.state)).to(device)
        action_batch = torch.LongTensor(batch.action).unsqueeze(1).to(device)
        reward_batch = torch.FloatTensor(batch.reward).unsqueeze(1).to(device)
        next_state_batch = torch.FloatTensor(np.array(batch.next_state)).to(device)
        done_batch = torch.FloatTensor(batch.done).unsqueeze(1).to(device)
        
        return state_batch, action_batch, reward_batch, next_state_batch, done_batch

    def __len__(self):
        return len(self.memory)

# -------------------------
# Training Functions
# -------------------------

def train_actor_critic():
    print(f"\n--- Starting Actor-Critic Training on {device} ---")
    env = gym.make(ENV_NAME)
    obs, _ = env.reset(seed=SEED)
    set_seed(env, SEED)

    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    actor = Actor(obs_dim, n_actions).to(device)
    critic = Critic(obs_dim).to(device)

    opt_actor = optim.Adam(actor.parameters(), lr=AC_LR_ACTOR)
    opt_critic = optim.Adam(critic.parameters(), lr=AC_LR_CRITIC)

    rewards_history = []
    actor_losses = []
    critic_losses = []
    
    start_time = time.time()
    total_steps = 0

    for ep in range(1, MAX_EPISODES + 1):
        state, _ = env.reset()
        ep_reward = 0
        done = False
        truncated = False
        
        ep_actor_loss = []
        ep_critic_loss = []

        while not (done or truncated):
            state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            
            # Action Selection
            probs = actor(state_t)
            dist = Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            
            # Value Estimation
            value = critic(state_t)
            
            # Step
            next_state, reward, done, truncated, _ = env.step(action.item())
            
            # Online Update (1-Step TD)
            with torch.no_grad():
                next_state_t = torch.FloatTensor(next_state).unsqueeze(0).to(device)
                next_val = critic(next_state_t)
                mask = 1 - float(done or truncated)
                target = reward + AC_GAMMA * next_val * mask
            
            advantage = target - value
            
            critic_loss = F.mse_loss(value, target)
            actor_loss = -log_prob * advantage.detach()
            
            opt_actor.zero_grad()
            actor_loss.backward()
            opt_actor.step()
            
            opt_critic.zero_grad()
            critic_loss.backward()
            opt_critic.step()
            
            ep_actor_loss.append(actor_loss.item())
            ep_critic_loss.append(critic_loss.item())
            
            state = next_state
            ep_reward += reward
            total_steps += 1

        rewards_history.append(ep_reward)
        actor_losses.append(np.mean(ep_actor_loss))
        critic_losses.append(np.mean(ep_critic_loss))
        
        avg_reward = np.mean(rewards_history[-100:])
        
        if ep % LOG_EVERY_EPISODES == 0:
            print(f"AC Episode {ep}\tReward: {ep_reward:.1f}\tAvg100: {avg_reward:.1f}\tSteps: {total_steps}")

        # if avg_reward >= TARGET_RUNNING_AVG:
        #     print(f"AC Solved at Episode {ep}!")
        #     break
            
    wall_time = time.time() - start_time
    print(f"Actor-Critic finished in {wall_time:.1f}s")
    
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, MODEL_PATH_AC)
    return rewards_history, actor_losses, critic_losses, wall_time, actor

def train_dqn():
    print(f"\n--- Starting DQN Training on {device} ---")
    env = gym.make(ENV_NAME)
    obs, _ = env.reset(seed=SEED)
    set_seed(env, SEED)
    
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    
    policy_net = DQN(obs_dim, n_actions).to(device)
    target_net = DQN(obs_dim, n_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    
    optimizer = optim.Adam(policy_net.parameters(), lr=DQN_LR)
    memory = ReplayBuffer(DQN_BUFFER_SIZE, DQN_BATCH_SIZE)
    
    rewards_history = []
    losses = []
    
    epsilon = DQN_EPS_START
    start_time = time.time()
    steps_done = 0
    
    for ep in range(1, MAX_EPISODES + 1):
        state, _ = env.reset()
        ep_reward = 0
        done = False
        truncated = False
        
        while not (done or truncated):
            # Epsilon Greedy Action
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
                    action = policy_net(state_t).argmax(dim=1).item()
            
            next_state, reward, done, truncated, _ = env.step(action)
            memory.push(state, action, reward, next_state, float(done or truncated))
            state = next_state
            ep_reward += reward
            steps_done += 1
            
            # Update Step (Required at EACH step for fair comparison)
            if len(memory) >= DQN_BATCH_SIZE:
                s_b, a_b, r_b, ns_b, d_b = memory.sample()
                
                # Compute Q(s,a)
                current_q = policy_net(s_b).gather(1, a_b)
                
                # Compute Target Q
                with torch.no_grad():
                    next_q = target_net(ns_b).max(1)[0].unsqueeze(1)
                    target_q = r_b + (DQN_GAMMA * next_q * (1 - d_b))
                
                loss = F.mse_loss(current_q, target_q)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                losses.append(loss.item())
            
            # Target Network Update
            if steps_done % DQN_TARGET_UPDATE_FREQ == 0:
                target_net.load_state_dict(policy_net.state_dict())
        
        epsilon = max(DQN_EPS_END, epsilon * DQN_EPS_DECAY)
        rewards_history.append(ep_reward)
        avg_reward = np.mean(rewards_history[-100:])
        
        if ep % LOG_EVERY_EPISODES == 0:
            print(f"DQN Episode {ep}\tReward: {ep_reward:.1f}\tAvg100: {avg_reward:.1f}\tEps: {epsilon:.2f}")

    wall_time = time.time() - start_time
    print(f"DQN finished in {wall_time:.1f}s")
    
    torch.save(policy_net.state_dict(), MODEL_PATH_DQN)
    return rewards_history, losses, wall_time, policy_net


def evaluate_and_record(agent, agent_type="AC", num_episodes=5):
    """
    Evaluates the agent for 5 episodes and records GIFs.
    """
    print(f"\nEvaluating {agent_type} for 5 episodes (Generating GIFs)...")
    
    # Wrapper to save video
    video_folder = os.path.join(GIF_DIR, f"{agent_type.lower()}_eval")
    env = gym.make(ENV_NAME, render_mode="rgb_array")
    env = RecordVideo(env, video_folder=video_folder, episode_trigger=lambda x: True, disable_logger=True)
    
    set_seed(env, SEED+999) # Different seed for eval
    
    rewards = []
    
    for i in range(num_episodes):
        state, _ = env.reset()
        done = False
        truncated = False
        ep_ret = 0
        
        while not (done or truncated):
            state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                if agent_type == "AC":
                    # For AC, agent is the Actor network
                    probs = agent(state_t)
                    action = torch.argmax(probs, dim=1).item() # Greedy eval
                else:
                    # For DQN, agent is Policy Net
                    action = agent(state_t).argmax(dim=1).item()
            
            state, r, done, truncated, _ = env.step(action)
            ep_ret += r
            
        rewards.append(ep_ret)
        print(f"Eval Ep {i+1}: {ep_ret:.1f}")
    
    env.close()
    return np.mean(rewards), np.std(rewards)

def main():
    # 1. Train Actor-Critic
    ac_rewards, ac_actor_loss, ac_critic_loss, ac_time, ac_model = train_actor_critic()
    
    # 2. Train DQN
    dqn_rewards, dqn_loss, dqn_time, dqn_model = train_dqn()
    
    # 3. Generate Plots
    print("\nGenerating Plots...")
    
    # Plot 1: Actor Loss (separate)
    plt.figure(figsize=(10, 5))
    plt.plot(ac_actor_loss, label="Actor Loss", alpha=0.5, color='blue')
    ma_actor = moving_average(ac_actor_loss, window_size=10)
    plt.plot(range(len(ac_actor_loss) - len(ma_actor), len(ac_actor_loss)), ma_actor, 
             label="Actor Loss (MA-10)", color='blue', linewidth=2)
    plt.xlabel("Episodes")
    plt.ylabel("Loss")
    plt.title("Actor Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{PLOT_DIR}/actor_loss.png")
    plt.close()
    
    # Plot 2: Critic Loss (separate)
    plt.figure(figsize=(10, 5))
    plt.plot(ac_critic_loss, label="Critic Loss", alpha=0.5, color='green')
    ma_critic = moving_average(ac_critic_loss, window_size=10)
    plt.plot(range(len(ac_critic_loss) - len(ma_critic), len(ac_critic_loss)), ma_critic, 
             label="Critic Loss (MA-10)", color='green', linewidth=2)
    plt.xlabel("Episodes")
    plt.ylabel("Loss")
    plt.title("Critic Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{PLOT_DIR}/critic_loss.png")
    plt.close()
    
    # Plot 3: Reward Comparison with raw and moving average
    plt.figure(figsize=(10, 5))
    plt.plot(ac_rewards, alpha=0.3, color='blue')
    ma_ac = moving_average(ac_rewards, window_size=10)
    plt.plot(range(len(ac_rewards) - len(ma_ac), len(ac_rewards)), ma_ac, 
             label=f"Actor-Critic MA-10 (Time: {ac_time/60:.1f}m)", color='blue', linewidth=2)
    
    plt.plot(dqn_rewards, alpha=0.3, color='orange')
    ma_dqn = moving_average(dqn_rewards, window_size=10)
    plt.plot(range(len(dqn_rewards) - len(ma_dqn), len(dqn_rewards)), ma_dqn, 
             label=f"DQN MA-10 (Time: {dqn_time/60:.1f}m)", color='orange', linewidth=2)
    
    plt.xlabel("Episodes")
    plt.ylabel("Reward")
    plt.title("Training Reward: Actor-Critic vs DQN")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{PLOT_DIR}/reward_comparison.png")
    plt.close()
    
    print(f"Plots saved to {PLOT_DIR}")

    # 4. Evaluation & GIFs
    # Note: We pass the models trained above
    ac_mean, ac_std = evaluate_and_record(ac_model, "AC", 5)
    dqn_mean, dqn_std = evaluate_and_record(dqn_model, "DQN", 5)

    # 5. Save Evaluation Metrics to JSON
    evaluation_results = {
        "Actor-Critic": {
            "mean_reward": float(ac_mean),
            "std_reward": float(ac_std),
            "training_time_seconds": float(ac_time)
        },
        "DQN": {
            "mean_reward": float(dqn_mean),
            "std_reward": float(dqn_std),
            "training_time_seconds": float(dqn_time)
        }
    }
    
    eval_json_path = "evaluation_results.json"
    with open(eval_json_path, 'w') as f:
        json.dump(evaluation_results, f, indent=4)
    print(f"\nEvaluation metrics saved to {eval_json_path}")

    # 6. Report Metrics
    print("\n" + "="*40)
    print("FINAL RESULTS REPORT")
    print("="*40)
    print(f"Convergence Speed (Wall Time):")
    print(f"  AC: {ac_time:.1f}s")
    print(f"  DQN: {dqn_time:.1f}s")
    print("-" * 20)
    print(f"Evaluation Metrics (5 Episodes):")
    print(f"  AC: {ac_mean:.2f} +/- {ac_std:.2f}")
    print(f"  DQN: {dqn_mean:.2f} +/- {dqn_std:.2f}")
    print("="*40)
    print(f"GIFs saved in {GIF_DIR}")
    print(f"Checkpoints saved in checkpoints")

if __name__ == "__main__":
    main()