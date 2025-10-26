import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import os
from collections import deque, namedtuple
import copy
import matplotlib.pyplot as plt

from cliff import MultiGoalCliffWalkingEnv

# Hyperparameters
NUM_SEEDS = 10
GAMMA = 0.99
EPS_START = 0.9
EPS_END = 0.05
EPS_DECAY = 1000
TAU = 0.005 # Soft update parameter for target network
LR = 1e-4
BATCH_SIZE = 128
MEMORY_SIZE = 10000
NUM_EPISODES = 500

# Define the Transition named tuple
Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward'))

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # if torch.cuda.is_available():
    #     torch.cuda.manual_seed(seed)
    #     torch.cuda.manual_seed_all(seed)
    # check for mps
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
        print("Using MPS backend")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def state_to_tensor(state, env):
    """Converts the environment's discrete state into a feature tensor."""
    grid_size = env.height * env.width
    checkpoint_status = state // grid_size
    position_index = state % grid_size
    
    y = position_index // env.width
    x = position_index % env.width

    # Create a binary representation for the two checkpoints
    checkpoints_binary = [(checkpoint_status >> i) & 1 for i in range(2)]
    
    # Normalize position and concatenate with checkpoint status
    features = [y / (env.height - 1), x / (env.width - 1)] + checkpoints_binary
    return torch.tensor(features, dtype=torch.float32).unsqueeze(0)

class ReplayMemory:
    """A cyclic buffer of bounded size that holds the transitions observed recently."""
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Save a transition"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

class LinearDQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearDQN, self).__init__()
        # A single linear layer
        self.fc1 = nn.Linear(input_dim, output_dim)
    
    def forward(self, x):
        # The forward pass simply applies the linear layer
        return self.fc1(x)

class NonLinearDQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(NonLinearDQN, self).__init__()
        # A non-linear network with two hidden layers
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, output_dim)
    
    def forward(self, x):
        # The forward pass applies ReLU activations to hidden layers
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

class DQNTrainer:
    def __init__(self, env, network, optimizer, seed=0):
        self.env = env
        self.policy_net = network
        self.target_net = copy.deepcopy(network) # Create a deep copy for the target network
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optimizer
        self.seed = seed
        self.memory = ReplayMemory(MEMORY_SIZE)
        self.steps_done = 0
        self.epsilon = EPS_START
        
    def select_action(self, state_tensor):
        """Selects an action using an epsilon-greedy policy."""
        self.epsilon = EPS_END + (EPS_START - EPS_END) * \
            np.exp(-1. * self.steps_done / EPS_DECAY)
        self.steps_done += 1
        
        if random.random() > self.epsilon:
            with torch.no_grad():
                # t.max(1) will return the largest column value of each row.
                # second column on max result is index of where max element was
                # found, so we pick action with the larger expected reward.
                return self.policy_net(state_tensor).max(1)[1].view(1, 1)
        else:
            return torch.tensor([[self.env.action_space.sample()]], dtype=torch.long)
    
    def optimize_model(self):
        """Performs a single step of the optimization."""
        if len(self.memory) < BATCH_SIZE:
            return
        
        transitions = self.memory.sample(BATCH_SIZE)
        # Transpose the batch (see https://stackoverflow.com/a/19343/3343043 for
        # detailed explanation). This converts batch-array of Transitions
        # to Transition of batch-arrays.
        batch = Transition(*zip(*transitions))

        # Compute a mask of non-final states and concatenate the batch elements
        non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, batch.next_state)), dtype=torch.bool)
        non_final_next_states = torch.cat([s for s in batch.next_state if s is not None])
        
        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)

        # Compute Q(s_t, a) - the model computes Q(s_t), then we select the
        # columns of actions taken. These are the actions which would've been taken
        # for each batch state according to policy_net
        state_action_values = self.policy_net(state_batch).gather(1, action_batch)

        # Compute V(s_{t+1}) for all next states.
        # Expected values of actions for non_final_next_states are computed based
        # on the "older" target_net; selecting their best reward with max(1)[0].
        # This is merged based on the mask, such that we'll have either the expected
        # state value or 0 in case the state was final.
        next_state_values = torch.zeros(BATCH_SIZE)
        with torch.no_grad():
            next_state_values[non_final_mask] = self.target_net(non_final_next_states).max(1)[0]
            
        # Compute the expected Q values
        expected_state_action_values = (next_state_values * GAMMA) + reward_batch

        # Compute Huber loss
        criterion = nn.SmoothL1Loss()
        loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

        # Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        # In-place gradient clipping
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()

        # Soft update of the target network's weights
        target_net_state_dict = self.target_net.state_dict()
        policy_net_state_dict = self.policy_net.state_dict()
        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*TAU + target_net_state_dict[key]*(1-TAU)
        self.target_net.load_state_dict(target_net_state_dict)

    def train(self, num_episodes):
        """Main training loop."""
        episode_rewards = []
        for i_episode in range(num_episodes):
            state, _ = self.env.reset()
            state = state_to_tensor(state, self.env)
            total_reward = 0
            terminated = False
            
            while not terminated:
                action = self.select_action(state)
                observation, reward, terminated, _, _ = self.env.step(action.item())
                total_reward += reward
                reward = torch.tensor([reward], dtype=torch.float32)
                
                if terminated:
                    next_state = None
                else:
                    next_state = state_to_tensor(observation, self.env)

                # Store the transition in memory
                self.memory.push(state, action, next_state, reward)

                # Move to the next state
                state = next_state

                # Perform one step of the optimization (on the policy network)
                self.optimize_model()

            episode_rewards.append(total_reward)
            if (i_episode + 1) % 100 == 0:
                print(f"Seed {self.seed}, Episode {i_episode+1}/{num_episodes}, Avg Reward (last 100): {np.mean(episode_rewards[-100:]):.2f}")

        return episode_rewards
    
    def evaluate(self, num_episodes=100):
        """Evaluate the agent's performance without exploration."""
        rewards = []
        for _ in range(num_episodes):
            state, _ = self.env.reset()
            state = state_to_tensor(state, self.env)
            total_reward = 0
            terminated = False
            while not terminated:
                with torch.no_grad():
                    action = self.policy_net(state).max(1)[1].view(1, 1)
                observation, reward, terminated, _, _ = self.env.step(action.item())
                total_reward += reward
                state = state_to_tensor(observation, self.env)
            rewards.append(total_reward)
        return np.mean(rewards), np.std(rewards)

def plot_rewards(rewards_dict, model_type):
    """Plots the training rewards for multiple seeds."""
    plt.figure(figsize=(12, 6))
    for seed, rewards in rewards_dict.items():
        # Calculate moving average
        moving_avg = np.convolve(rewards, np.ones(100)/100, mode='valid')
        plt.plot(moving_avg, label=f'Seed {seed}', alpha=0.5)

    # Calculate and plot the mean of all seeds
    all_rewards = np.array(list(rewards_dict.values()))
    mean_rewards = np.mean(all_rewards, axis=0)
    mean_moving_avg = np.convolve(mean_rewards, np.ones(100)/100, mode='valid')
    plt.plot(mean_moving_avg, label='Mean', color='black', linewidth=2)
    
    plt.title(f'Training Rewards for {model_type} DQN')
    plt.xlabel('Episode')
    plt.ylabel('Moving Average Reward (100 episodes)')
    plt.legend()
    plt.grid(True)
    
    # Ensure plots directory exists
    if not os.path.exists('plots'):
        os.makedirs('plots')
    
    plt.savefig(f'plots/cliff_average_rewards_{model_type.lower()}.png')
    plt.close()

def main():
    # Ensure models directory exists
    if not os.path.exists('models'):
        os.makedirs('models')
        
    input_dim = 4  # State representation dimension [y, x, checkA, checkB]
    
    # Environments
    train_env = MultiGoalCliffWalkingEnv(train=True)
    eval_env = MultiGoalCliffWalkingEnv(train=False)
    
    output_dim = train_env.action_space.n
    
    # --- Train Linear Agent ---
    print("Training Linear Agent...")
    linear_rewards_all_seeds = {}
    best_linear_model_state = None
    best_avg_reward = -np.inf

    for seed in range(NUM_SEEDS):
        set_seed(seed)
        linear_net = LinearDQN(input_dim, output_dim)
        optimizer = optim.AdamW(linear_net.parameters(), lr=LR, amsgrad=True)
        trainer = DQNTrainer(train_env, linear_net, optimizer, seed)
        
        rewards = trainer.train(NUM_EPISODES)
        linear_rewards_all_seeds[seed] = rewards
        
        # Check if this is the best model so far
        current_avg_reward = np.mean(rewards[-100:])
        if current_avg_reward > best_avg_reward:
            best_avg_reward = current_avg_reward
            best_linear_model_state = copy.deepcopy(linear_net.state_dict())
            print(f"New best linear model found at seed {seed} with avg reward {best_avg_reward:.2f}")

    # Save the best linear model
    torch.save(best_linear_model_state, 'models/best.linear.pt')
    plot_rewards(linear_rewards_all_seeds, "Linear")
    print("Best linear model saved.")

    # --- Train Non-Linear Agent ---
    print("\nTraining Non-Linear Agent...")
    nonlinear_rewards_all_seeds = {}
    best_nonlinear_model_state = None
    best_avg_reward = -np.inf

    for seed in range(NUM_SEEDS):
        set_seed(seed)
        nonlinear_net = NonLinearDQN(input_dim, output_dim)
        optimizer = optim.AdamW(nonlinear_net.parameters(), lr=LR, amsgrad=True)
        trainer = DQNTrainer(train_env, nonlinear_net, optimizer, seed)

        rewards = trainer.train(NUM_EPISODES)
        nonlinear_rewards_all_seeds[seed] = rewards

        current_avg_reward = np.mean(rewards[-100:])
        if current_avg_reward > best_avg_reward:
            best_avg_reward = current_avg_reward
            best_nonlinear_model_state = copy.deepcopy(nonlinear_net.state_dict())
            print(f"New best non-linear model found at seed {seed} with avg reward {best_avg_reward:.2f}")
    
    # Save the best non-linear model
    torch.save(best_nonlinear_model_state, 'models/best.nonlinear.pt')
    plot_rewards(nonlinear_rewards_all_seeds, "NonLinear")
    print("Best non-linear model saved.")

    # --- Evaluation ---
    print("\nEvaluation...")
    
    # Evaluate Linear Model
    linear_model = LinearDQN(input_dim, output_dim)
    linear_model.load_state_dict(torch.load('models/best.linear.pt'))
    linear_trainer = DQNTrainer(eval_env, linear_model, None) # Optimizer not needed for eval
    mean_reward, std_reward = linear_trainer.evaluate(100)
    print(f"Linear Model on Eval Env - Mean: {mean_reward:.2f}, Std: {std_reward:.2f}")

    # Evaluate Non-Linear Model
    nonlinear_model = NonLinearDQN(input_dim, output_dim)
    nonlinear_model.load_state_dict(torch.load('models/best.nonlinear.pt'))
    nonlinear_trainer = DQNTrainer(eval_env, nonlinear_model, None)
    mean_reward, std_reward = nonlinear_trainer.evaluate(100)
    print(f"Non-Linear Model on Eval Env - Mean: {mean_reward:.2f}, Std: {std_reward:.2f}")

if __name__ == '__main__':
    main()
