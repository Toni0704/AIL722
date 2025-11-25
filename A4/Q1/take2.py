import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
from collections import deque, namedtuple
import matplotlib.pyplot as plt
import json
import os

# --- Configuration & Hyperparameters ---
# Ensuring fairness: Both agents use exact same parameters
HYPERPARAMS = {
    "BATCH_SIZE": 64,
    "GAMMA": 0.99,
    "EPS_START": 1.0,
    "EPS_END": 0.01,
    "EPS_DECAY": 0.995,
    "LR": 5e-4,
    "TAU": 1e-3,            # Soft update rate
    "MEMORY_SIZE": 100000,
    "TRAIN_EPISODES": 1500,  # Adjust as needed (400-600 usually suffices for LunarLander)
    "EVAL_EPISODES": 100,
    "HIDDEN_SIZE": 64,
    "SEED": 42
}

# Create directories for output
os.makedirs("plots", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Set random seeds for reproducibility
torch.manual_seed(HYPERPARAMS["SEED"])
np.random.seed(HYPERPARAMS["SEED"])
random.seed(HYPERPARAMS["SEED"])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 1. Network Architecture (Shared) ---
class QNetwork(nn.Module):
    """
    A simple Feed Forward Neural Network.
    Input: State (8)
    Output: Action Values (4)
    """
    def __init__(self, state_size, action_size, seed, fc1_units=HYPERPARAMS["HIDDEN_SIZE"], fc2_units=HYPERPARAMS["HIDDEN_SIZE"]):
        super(QNetwork, self).__init__()
        self.seed = torch.manual_seed(seed)
        self.fc1 = nn.Linear(state_size, fc1_units)
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.fc3 = nn.Linear(fc2_units, action_size)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# --- 2. Replay Buffer (Shared) ---
class ReplayBuffer:
    def __init__(self, action_size, buffer_size, batch_size, seed):
        self.action_size = action_size
        self.memory = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.experience = namedtuple("Experience", field_names=["state", "action", "reward", "next_state", "done"])
        self.seed = random.seed(seed)

    def add(self, state, action, reward, next_state, done):
        e = self.experience(state, action, reward, next_state, done)
        self.memory.append(e)

    def sample(self):
        experiences = random.sample(self.memory, k=self.batch_size)

        states = torch.from_numpy(np.vstack([e.state for e in experiences if e is not None])).float().to(device)
        actions = torch.from_numpy(np.vstack([e.action for e in experiences if e is not None])).long().to(device)
        rewards = torch.from_numpy(np.vstack([e.reward for e in experiences if e is not None])).float().to(device)
        next_states = torch.from_numpy(np.vstack([e.next_state for e in experiences if e is not None])).float().to(device)
        dones = torch.from_numpy(np.vstack([e.done for e in experiences if e is not None]).astype(np.uint8)).float().to(device)

        return (states, actions, rewards, next_states, dones)

    def __len__(self):
        return len(self.memory)

# --- 3. The Agent (Handles both DQN and Double DQN) ---
class Agent:
    def __init__(self, state_size, action_size, seed, double_dqn=False):
        self.state_size = state_size
        self.action_size = action_size
        self.seed = random.seed(seed)
        self.double_dqn = double_dqn # Boolean flag to toggle algorithms

        # Q-Network
        self.qnetwork_local = QNetwork(state_size, action_size, seed).to(device)
        self.qnetwork_target = QNetwork(state_size, action_size, seed).to(device)
        self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr=HYPERPARAMS["LR"])

        # Replay memory
        self.memory = ReplayBuffer(action_size, HYPERPARAMS["MEMORY_SIZE"], HYPERPARAMS["BATCH_SIZE"], seed)
        
        # Initialize time step (for updating every UPDATE_EVERY steps)
        self.t_step = 0
        self.update_every = 4

    def step(self, state, action, reward, next_state, done):
        # Save experience in replay memory
        self.memory.add(state, action, reward, next_state, done)
        
        # Learn every UPDATE_EVERY time steps.
        self.t_step = (self.t_step + 1) % self.update_every
        if self.t_step == 0:
            # If enough samples are available in memory, get random subset and learn
            if len(self.memory) > HYPERPARAMS["BATCH_SIZE"]:
                experiences = self.memory.sample()
                self.learn(experiences, HYPERPARAMS["GAMMA"])

    def act(self, state, eps=0.):
        """Returns actions for given state as per current policy."""
        state = torch.from_numpy(state).float().unsqueeze(0).to(device)
        self.qnetwork_local.eval()
        with torch.no_grad():
            action_values = self.qnetwork_local(state)
        self.qnetwork_local.train()

        # Epsilon-greedy action selection
        if random.random() > eps:
            return np.argmax(action_values.cpu().data.numpy())
        else:
            return random.choice(np.arange(self.action_size))
            
    def get_q_values(self, state):
        """Helper for Task 4: Get raw Q-values for a state"""
        state = torch.from_numpy(state).float().unsqueeze(0).to(device)
        self.qnetwork_local.eval()
        with torch.no_grad():
            action_values = self.qnetwork_local(state)
        self.qnetwork_local.train()
        return action_values.cpu().data.numpy()[0]

    def learn(self, experiences, gamma):
        """Update value parameters using given batch of experience tuples."""
        states, actions, rewards, next_states, dones = experiences

        # ------------------- Critical Section: Task 1 Implementation -------------------
        
        if self.double_dqn:
            # --- Double DQN Logic ---
            # 1. Select best action using Online (Local) Network
            best_actions_indices = self.qnetwork_local(next_states).detach().argmax(1).unsqueeze(1)
            # 2. Evaluate that action using Target Network
            Q_targets_next = self.qnetwork_target(next_states).detach().gather(1, best_actions_indices)
        else:
            # --- Standard DQN Logic ---
            # Select AND Evaluate using Target Network (Max operator)
            Q_targets_next = self.qnetwork_target(next_states).detach().max(1)[0].unsqueeze(1)

        # Compute Q targets for current states 
        Q_targets = rewards + (gamma * Q_targets_next * (1 - dones))

        # -------------------------------------------------------------------------------

        # Get expected Q values from local model
        Q_expected = self.qnetwork_local(states).gather(1, actions)

        # Compute loss
        loss = F.mse_loss(Q_expected, Q_targets)
        # Minimize the loss
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # ------------------- Soft Update Target Network -------------------
        self.soft_update(self.qnetwork_local, self.qnetwork_target, HYPERPARAMS["TAU"])

    def soft_update(self, local_model, target_model, tau):
        """θ_target = τ*θ_local + (1 - τ)*θ_target"""
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau*local_param.data + (1.0-tau)*target_param.data)
            
    def save(self, filename):
        torch.save(self.qnetwork_local.state_dict(), filename)

    def load(self, filename):
        self.qnetwork_local.load_state_dict(torch.load(filename))
        self.qnetwork_local.eval() # Set to eval mode

# --- Training Loop ---
def train_agent(env, agent, n_episodes=HYPERPARAMS["TRAIN_EPISODES"], 
                eps_start=HYPERPARAMS["EPS_START"], 
                eps_end=HYPERPARAMS["EPS_END"], 
                eps_decay=HYPERPARAMS["EPS_DECAY"]):
    
    scores = []
    scores_window = deque(maxlen=100)
    eps = eps_start
    
    print(f"\nStarting training for: {'Double DQN' if agent.double_dqn else 'DQN'}")
    
    for i_episode in range(1, n_episodes + 1):
        state, _ = env.reset()
        score = 0
        done = False
        truncated = False
        
        while not (done or truncated):
            action = agent.act(state, eps)
            next_state, reward, done, truncated, _ = env.step(action)
            agent.step(state, action, reward, next_state, done or truncated)
            state = next_state
            score += reward
            
        scores_window.append(score)
        scores.append(score)
        eps = max(eps_end, eps_decay * eps)
        
        print(f'\rEpisode {i_episode}\tAverage Score: {np.mean(scores_window):.2f}', end="")
        if i_episode % 100 == 0:
            print(f'\rEpisode {i_episode}\tAverage Score: {np.mean(scores_window):.2f}')
            
    return scores

# --- Evaluation Loop ---
def evaluate_agent(env, agent, n_episodes=HYPERPARAMS["EVAL_EPISODES"]):
    """
    Runs evaluation for 100 episodes.
    Returns: 
    1. List of total rewards per episode.
    2. List of Q-values for every step (for plotting Task 4).
    """
    scores = []
    # Dictionary to store Q-values per action index: {0: [], 1: [], ...}
    q_values_history = {0: [], 1: [], 2: [], 3: []}
    
    for i in range(n_episodes):
        state, _ = env.reset()
        score = 0
        done = False
        truncated = False
        
        while not (done or truncated):
            # Task 4: Record Q-values before taking action
            qs = agent.get_q_values(state)
            for action_idx in range(4):
                q_values_history[action_idx].append(qs[action_idx])
            
            # Select greedy action (eps=0)
            action = agent.act(state, eps=0.0)
            next_state, reward, done, truncated, _ = env.step(action)
            
            score += reward
            state = next_state
            
        scores.append(score)
        
    return scores, q_values_history

# --- Main Execution ---
if __name__ == "__main__":
    env = gym.make('LunarLander-v3')
    state_shape = env.observation_space.shape[0]
    action_shape = env.action_space.n

    # --- Task 1 & 2: Train DQN and Double DQN ---
    
    # 1. Train Standard DQN
    agent_dqn = Agent(state_shape, action_shape, HYPERPARAMS["SEED"], double_dqn=False)
    scores_dqn = train_agent(env, agent_dqn)
    agent_dqn.save("models/dqn.pt")
    
    # 2. Train Double DQN
    agent_ddqn = Agent(state_shape, action_shape, HYPERPARAMS["SEED"], double_dqn=True)
    scores_ddqn = train_agent(env, agent_ddqn)
    agent_ddqn.save("models/ddqn.pt")

    # --- Plot Task 2: Training Rewards ---
    plt.figure(figsize=(10, 6))
    plt.plot(np.arange(len(scores_dqn)), scores_dqn, label='DQN', alpha=0.8)
    plt.plot(np.arange(len(scores_ddqn)), scores_ddqn, label='Double DQN', alpha=0.8)
    plt.ylabel('Score')
    plt.xlabel('Episode #')
    plt.title('Training Rewards Comparison')
    plt.legend()
    plt.savefig('plots/reward_curves.png')
    print("\nSaved plots/reward_curves.png")

    # --- Task 3: Evaluation ---
    print("\nEvaluating DQN...")
    eval_rewards_dqn, q_vals_dqn = evaluate_agent(env, agent_dqn)
    
    print("Evaluating Double DQN...")
    eval_rewards_ddqn, q_vals_ddqn = evaluate_agent(env, agent_ddqn)

    # Calculate statistics
    results = {
        "DQN": {
            "mean_return": float(np.mean(eval_rewards_dqn)),
            "std_return": float(np.std(eval_rewards_dqn))
        },
        "Double_DQN": {
            "mean_return": float(np.mean(eval_rewards_ddqn)),
            "std_return": float(np.std(eval_rewards_ddqn))
        }
    }
    
    with open('evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    print("Saved evaluation_results.json")

    # --- Task 4: Per-action Q-value Comparison (2x2 Plot) ---
    # We take a subset of steps to plot to keep the graph readable (e.g., first 500 steps of eval)
    plot_steps = 500 
    
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Q-Value Predictions over {plot_steps} Steps (Evaluation Phase)')
    
    action_names = ["Do Nothing", "Fire Left", "Fire Main", "Fire Right"]
    
    for i, ax in enumerate(axs.flat):
        # Flattening logic: 0->(0,0), 1->(0,1), 2->(1,0), 3->(1,1)
        
        dqn_data = q_vals_dqn[i][:plot_steps]
        ddqn_data = q_vals_ddqn[i][:plot_steps]
        
        ax.plot(dqn_data, label='DQN', color='blue', alpha=0.7)
        ax.plot(ddqn_data, label='Double DQN', color='orange', alpha=0.7)
        
        ax.set_title(f'Action {i}: {action_names[i]}')
        ax.set_ylabel('Q-Value Estimate')
        ax.set_xlabel('Step')
        ax.legend()
        
    plt.tight_layout()
    plt.savefig('plots/q_values_per_action.png')
    print("Saved plots/q_values_per_action.png")
    
    print("\nAssignment Complete.")