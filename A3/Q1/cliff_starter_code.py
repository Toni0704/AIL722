import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import os
import copy
import json
import matplotlib.pyplot as plt
from collections import deque, namedtuple
from itertools import count
from tqdm import tqdm

# --- cliff.py is assumed to be in the same directory ---
from cliff import MultiGoalCliffWalkingEnv 

# --- Hyperparameters ---
SEED = 509 

# --- NEW: Organized Hyperparams ---
# We use soft updates (TAU) so no TARGET_UPDATE_FREQ
LIN_PARAMS = dict(
    NUM_EPISODES = 5000,      # A reasonable number for the linear model
    LEARNING_RATE = 1e-4,     
    GAMMA = 0.99,            
    BUFFER_SIZE = 100000,      
    BATCH_SIZE = 64,           
    TAU = 0.001,               # For soft target updates
    # PER Params
    ALPHA = 0.6,               
    BETA_START = 0.4,          
    BETA_END = 1.0,            
    BETA_ANNEAL_STEPS = 50000, # Anneal over 50k steps
    # Epsilon Params (per-step decay)
    EPSILON_START = 1.0,       
    EPSILON_END = 0.05,        
    EPSILON_DECAY = 200000     # Decay over 200k steps
)

NONLIN_PARAMS = dict(
    NUM_EPISODES = 80000,      # More episodes for the harder problem
    LEARNING_RATE = 1e-4,     
    GAMMA = 0.99,            
    BUFFER_SIZE = 200000,      # Larger buffer for non-linear
    BATCH_SIZE = 128,          # Larger batch size
    TAU = 0.001,               # For soft target updates
    # PER Params
    ALPHA = 0.6,               
    BETA_START = 0.4,          
    BETA_END = 1.0,            
    BETA_ANNEAL_STEPS = 100000, # Anneal over 100k steps
    # Epsilon Params (per-step decay)
    EPSILON_START = 1.0,       
    EPSILON_END = 0.05,        
    EPSILON_DECAY = 500000     # Slower decay for more exploration
)

MAX_EPISODE_LEN = 500      

# Define the Transition named tuple
Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward', 'done'))

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        print("Using CUDA")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        # MPS (Apple Silicon) doesn't provide a separate manual_seed API;
        # torch.manual_seed already set above is used for reproducibility on MPS.
        print("Using MPS (Apple Silicon)")
    else:
        print("Using CPU")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(SEED)

# --- IMPROVED: state_to_tensor ---
# Normalized to [0, 1] using (max - 1)
def state_to_tensor(state, env):
    grid_size = env.height * env.width
    checkpoint_status = state // grid_size
    position_index = state % grid_size
    y = position_index // env.width
    x = position_index % env.width
    
    # Correctly handle 2 checkpoints
    checkA = (checkpoint_status >> 1) & 1
    checkB = checkpoint_status & 1
    
    # Normalize coordinates from 0 to 1
    features = [y / (env.height - 1), x / (env.width - 1), float(checkA), float(checkB)]
    return torch.tensor(features, dtype=torch.float32).unsqueeze(0)

# --- SumTree Class for PER (Unchanged) ---
class SumTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)  # Stores priorities
        self.data = np.zeros(capacity, dtype=object) # Stores transitions
        self.size = 0
        self.ptr = 0

    def add(self, priority, data):
        idx = self.ptr + self.capacity - 1
        self.data[self.ptr] = data
        self.update(idx, priority)
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def update(self, idx, priority):
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        
        # Propagate the change up the tree
        while idx != 0:
            idx = (idx - 1) // 2
            self.tree[idx] += change

    def get_leaf(self, s):
        idx = 0
        while True:
            left = 2 * idx + 1
            right = left + 1
            if left >= len(self.tree):
                break
            if s <= self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = right
        
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]

    @property
    def total_priority(self):
        return self.tree[0]

    def __len__(self):
        return self.size

# --- PERBuffer Class (Unchanged) ---
class PERBuffer:
    def __init__(self, capacity, alpha):
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.epsilon = 1e-6  # Small value to ensure no priority is zero
        self.max_priority = 1.0 # Initial max priority

    def push(self, transition):
        # New transitions are added with the *highest* priority
        priority = self.max_priority
        self.tree.add(priority, transition)

    def sample(self, batch_size, beta):
        batch = []
        idxs = []
        priorities = []
        segment = self.tree.total_priority / batch_size

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            
            idx, priority, data = self.tree.get_leaf(s)
            
            # Handle edge case where data might be None if buffer is just filling
            if data is None:
                # Fallback: sample randomly from the filled part
                rand_idx = np.random.randint(0, self.tree.size)
                data = self.tree.data[rand_idx]
                idx = rand_idx + self.tree.capacity - 1
                priority = self.tree.tree[idx]

            batch.append(data)
            idxs.append(idx)
            priorities.append(priority)

        sampling_probs = np.array(priorities) / (self.tree.total_priority + 1e-10)
        
        # Calculate Importance-Sampling (IS) weights
        weights = (len(self) * sampling_probs) ** (-beta)
        weights /= (weights.max() + 1e-10) # Normalize for stability
        weights = torch.tensor(weights, dtype=torch.float32)

        return batch, idxs, weights

    def update_priorities(self, idxs, td_errors):
        priorities = (np.abs(td_errors) + self.epsilon) ** self.alpha
        
        for idx, priority in zip(idxs, priorities):
            self.tree.update(idx, priority)
        
        # Update the max priority seen so far
        if priorities.size > 0:
            self.max_priority = max(self.max_priority, priorities.max())

    def __len__(self):
        return len(self.tree)

# --- Q-Network Definitions ---
class LinearDQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearDQN, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)
    def forward(self, x):
        return self.linear(x)

# --- IMPROVED: NonLinearDQN with LayerNorm ---
class NonLinearDQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(NonLinearDQN, self).__init__()
        self.layer1 = nn.Linear(input_dim, 256)
        self.ln1 = nn.LayerNorm(256) # Added LayerNorm
        self.layer2 = nn.Linear(256, 512)
        self.ln2 = nn.LayerNorm(512) # Added LayerNorm
        self.layer3 = nn.Linear(512, 256)
        self.ln3 = nn.LayerNorm(256) # Added LayerNorm
        self.layer4 = nn.Linear(256, 128)
        self.layer5 = nn.Linear(128, output_dim)
        
    def forward(self, x):
        x = F.relu(self.ln1(self.layer1(x)))
        x = F.relu(self.ln2(self.layer2(x)))
        x = F.relu(self.ln3(self.layer3(x)))
        x = F.relu(self.layer4(x)) # No norm on last hidden layer
        return self.layer5(x)

# --- MODIFIED: DQNTrainer ---
class DQNTrainer:
    def __init__(self, env, network, optimizer, params, seed=SEED):
        self.env = env
        self.net = network
        self.optimizer = optimizer
        self.seed = seed
        
        self.target_net = copy.deepcopy(network)
        self.target_net.eval()
        
        # --- Store params ---
        self.params = params
        self.gamma = params["GAMMA"]
        self.tau = params["TAU"]
        self.batch_size = params["BATCH_SIZE"]
        
        self.memory = PERBuffer(params["BUFFER_SIZE"], params["ALPHA"])
        
        self.epsilon = params["EPSILON_START"]
        self.eps_end = params["EPSILON_END"]
        # --- IMPROVED: Epsilon decay calculation (per-step) ---
        self.eps_decay_rate = (params["EPSILON_START"] - params["EPSILON_END"]) / params["EPSILON_DECAY"]
        
        self.steps_done = 0
        self.all_episode_rewards = []
        self.rolling_avg_rewards = deque(maxlen=100)
        
        self.beta = params["BETA_START"]
        self.beta_inc = (params["BETA_END"] - params["BETA_START"]) / params["BETA_ANNEAL_STEPS"]

    def select_action(self, state_tensor):
        # --- IMPROVED: Use per-step epsilon decay ---
        self.epsilon = max(self.eps_end, self.epsilon - self.eps_decay_rate)
        self.steps_done += 1

        if random.random() > self.epsilon:
            with torch.no_grad():
                return self.net(state_tensor).max(1)[1].view(1, 1)
        else:
            return torch.tensor([[random.randrange(self.env.action_space.n)]], dtype=torch.long)
    
    # --- NEW: Soft update function ---
    def soft_update(self):
        for target_param, local_param in zip(self.target_net.parameters(), self.net.parameters()):
            target_param.data.copy_(self.tau * local_param.data + (1.0 - self.tau) * target_param.data)

    def optimize_model(self):
        if len(self.memory) < self.batch_size:
            return
        
        # Anneal beta
        self.beta = min(self.params["BETA_END"], self.beta + self.beta_inc)
        
        transitions, idxs, weights = self.memory.sample(self.batch_size, self.beta)
        batch = Transition(*zip(*transitions)) # Convert list of transitions to batch

        non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, batch.next_state)), dtype=torch.bool)
        
        # Handle case where all next_states are None
        if non_final_mask.any():
            next_state_batch = torch.cat([s for s in batch.next_state if s is not None])
        else:
            next_state_batch = torch.empty(0, self.net.layer1.in_features) # Match input dim

        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)

        state_action_values = self.net(state_batch).gather(1, action_batch)

        next_state_values = torch.zeros(self.batch_size)
        with torch.no_grad():
            if non_final_mask.any():
                # --- Double DQN Logic ---
                next_actions = self.net(next_state_batch).max(1)[1].unsqueeze(1)
                next_state_values[non_final_mask] = self.target_net(next_state_batch).gather(1, next_actions).squeeze(1)
            
        expected_state_action_values = (next_state_values * self.gamma) + reward_batch.squeeze(1)

        # --- Compute Loss with IS Weights ---
        loss = F.smooth_l1_loss(state_action_values.squeeze(1), expected_state_action_values, reduction='none')
        weighted_loss = (loss * weights).mean()

        self.optimizer.zero_grad()
        weighted_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.optimizer.step()

        # --- Update Priorities in Buffer ---
        td_errors = (expected_state_action_values - state_action_values.squeeze(1)).abs().detach().cpu().numpy()
        self.memory.update_priorities(idxs, td_errors)

        # --- !! CRITICAL FIX: Soft update is now done *after* optimization !! ---
        self.soft_update()

    def train(self, num_episodes):
        print(f"Starting training for Seed {self.seed}...")
        
        pbar = tqdm(range(num_episodes), desc=f"Training Seed {self.seed}")
        for i_episode in pbar:
            state, _ = self.env.reset(seed=self.seed + i_episode)
            state_tensor = state_to_tensor(state, self.env)
            episode_reward = 0
            
            for t in range(MAX_EPISODE_LEN):
                # Epsilon decay is now handled *inside* select_action
                action = self.select_action(state_tensor) 
                
                next_state, reward, done, trunc, _ = self.env.step(action.item())
                episode_reward += reward
                
                reward_tensor = torch.tensor([[reward]], dtype=torch.float32)
                done_tensor = torch.tensor([[float(done)]]) # Use float for done

                if done or trunc: # End if terminated or truncated
                    next_state_tensor = None
                else:
                    next_state_tensor = state_to_tensor(next_state, self.env)
                
                self.memory.push(Transition(state_tensor, action, next_state_tensor, reward_tensor, done_tensor))
                
                state_tensor = next_state_tensor
                
                # Optimize model every step
                self.optimize_model()
                
                # --- !! REMOVED: No more separate target update logic !! ---
                
                if done or trunc:
                    self.all_episode_rewards.append(episode_reward)
                    self.rolling_avg_rewards.append(episode_reward)
                    break
            
            if i_episode % 100 == 0:
                avg_r = np.mean(self.rolling_avg_rewards) if self.rolling_avg_rewards else 0.0
                pbar.set_description(f"Training Seed {self.seed} (Avg. R: {avg_r:.2f}, Eps: {self.epsilon:.2f})")

        print(f"Finished training for Seed {self.seed}.")
        return self.all_episode_rewards

# --- Helper Functions (Unchanged) ---

def plot_rewards(rewards, title, filename):
    plt.figure(figsize=(10, 5))
    plt.plot(rewards, label='Episode Reward', alpha=0.6)
    if len(rewards) >= 100:
        rolling_avg = np.convolve(rewards, np.ones(100)/100, mode='valid')
        plt.plot(range(99, len(rewards)), rolling_avg, label='100-episode Rolling Average', color='red', linewidth=2)
    plt.title(title)
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    plt.close()
    print(f"Saved plot to {filename}")

def evaluate_agent(net, eval_env, num_episodes=100):
    net.eval()
    eval_rewards = []
    
    for _ in tqdm(range(num_episodes), desc="Evaluating Agent"):
        state, _ = eval_env.reset()
        episode_reward = 0
        
        for t in range(MAX_EPISODE_LEN):
            state_tensor = state_to_tensor(state, eval_env)
            with torch.no_grad():
                action = net(state_tensor).max(1)[1].view(1, 1)
                
            next_state, reward, done, trunc, _ = eval_env.step(action.item())
            episode_reward += reward
            state = next_state
            
            if done or trunc:
                break
            
        eval_rewards.append(episode_reward)
        
    net.train()
    
    mean = np.mean(eval_rewards)
    std = np.std(eval_rewards)
    return mean, std

# --- MODIFIED: main ---
def main():
    os.makedirs('models', exist_ok=True)
    os.makedirs('plots', exist_ok=True)
    os.makedirs('evaluation', exist_ok=True)

    # Use a temp env to get dims
    temp_env = MultiGoalCliffWalkingEnv(train=True)
    input_dim = 4 # From our state_to_tensor function
    output_dim = temp_env.action_space.n
    del temp_env

    # --- Train Linear Agent ---
    print("Training Linear Agent...")
    train_env = MultiGoalCliffWalkingEnv(train=True)
    linear_net = LinearDQN(input_dim, output_dim)
    optimizer = optim.Adam(linear_net.parameters(), lr=LIN_PARAMS["LEARNING_RATE"])
    
    trainer = DQNTrainer(train_env, linear_net, optimizer, LIN_PARAMS, SEED)
    linear_episode_rewards = trainer.train(LIN_PARAMS["NUM_EPISODES"])
    
    torch.save(linear_net.state_dict(), 'models/best_linear.pt')
    print("Saved linear model to models/best_linear.pt")

    # --- Train Non-Linear Agent ---
    print("\nTraining Non-Linear Agent...")
    train_env = MultiGoalCliffWalkingEnv(train=True)
    nonlinear_net = NonLinearDQN(input_dim, output_dim)
    optimizer = optim.Adam(nonlinear_net.parameters(), lr=NONLIN_PARAMS["LEARNING_RATE"])
    
    trainer = DQNTrainer(train_env, nonlinear_net, optimizer, NONLIN_PARAMS, SEED)
    nonlinear_episode_rewards = trainer.train(NONLIN_PARAMS["NUM_EPISODES"])
    
    torch.save(nonlinear_net.state_dict(), 'models/best_nonlinear.pt')
    print("Saved non-linear model to models/best_nonlinear.pt")

    # --- Create Training Reward Plots ---
    print("\nGenerating plots...")
    plot_rewards(linear_episode_rewards, 
                 'Linear DQN Training Rewards (PER + DDQN)', 
                 'plots/cliff_average_rewards_linear.png')
    
    plot_rewards(nonlinear_episode_rewards, 
                 'Non-Linear DQN Training Rewards (PER + DDQN)', 
                 'plots/cliff_average_rewards_nonlinear.png')

    # --- Evaluation ---
    print("\nEvaluating models...")
    eval_env = MultiGoalCliffWalkingEnv(train=False)
    eval_results = {}
    
    # Evaluate linear model
    linear_mean, linear_std = evaluate_agent(linear_net, eval_env, num_episodes=100)
    eval_results['linear'] = {'mean_reward': linear_mean, 'std_reward': linear_std}
    print(f"Linear Model Evaluation: Mean={linear_mean:.2f}, Std={linear_std:.2f}")

    # Evaluate non-linear model
    nonlinear_mean, nonlinear_std = evaluate_agent(nonlinear_net, eval_env, num_episodes=100)
    eval_results['nonlinear'] = {'mean_reward': nonlinear_mean, 'std_reward': nonlinear_std}
    print(f"Non-Linear Model Evaluation: Mean={nonlinear_mean:.2f}, Std={nonlinear_std:.2f}")

    # Save evaluation results to JSON
    results_filepath = 'evaluation/cliff_evaluation_results.json'
    with open(results_filepath, 'w') as f:
        json.dump(eval_results, f, indent=4)
    print(f"Saved evaluation results to {results_filepath}")
    
    print("\nAll tasks complete.")

if __name__ == '__main__':
    main()