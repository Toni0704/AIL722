import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import os
from collections import deque
import copy
import matplotlib.pyplot as plt

from cliff import MultiGoalCliffWalkingEnv

# Hyperparameters
NUM_SEEDS = 10
NUM_EPISODES = 500
LR = 1e-4

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
        print("Using MPS backend")
    # elif torch.cuda.is_available():
    #     torch.cuda.manual_seed(seed)
    #     torch.cuda.manual_seed_all(seed)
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

    checkpoints_binary = [(checkpoint_status >> i) & 1 for i in range(2)]
    
    features = [y / env.height, x / env.width] + checkpoints_binary
    return torch.tensor(features, dtype=torch.float32).unsqueeze(0)

class LinearDQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearDQN, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim)
    
    def forward(self, x):
        return self.fc(x)

class NonLinearDQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(NonLinearDQN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_dim)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)  

class DQNTrainer:
    def __init__(self, env, network, optimizer, seed=0):
        self.env = env
        self.net = network
        self.optimizer = optimizer
        self.seed = seed
        # Initialize target network, replay buffer, epsilon, etc.
        self.target_net = copy.deepcopy(network)
        self.replay_buffer = deque(maxlen=10000)
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
        self.gamma = 0.99

    def select_action(self, state_tensor):
        if random.random() < self.epsilon:
            return self.env.action_space.sample()
        with torch.no_grad():
            q_values = self.net(state_tensor)
            return q_values.argmax().item()

    def optimize_model(self):
        # Implement DQN loss computation and backpropagation
        if len(self.replay_buffer) < 32:
            return
        batch = random.sample(self.replay_buffer, 32)
        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.cat(states)
        actions = torch.tensor(actions)
        rewards = torch.tensor(rewards)
        non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, next_states)), dtype=torch.bool)
        # Concatenate only the non-terminal next states
        non_final_next_states = torch.cat([s for s in next_states if s is not None])
        dones = torch.tensor(dones)

        q_values = self.net(states)
        with torch.no_grad():
            next_q_values = self.target_net(non_final_next_states)
            
        target_q_values = rewards + self.gamma * next_q_values.max(1)[0] * (1 - dones)

        loss = F.mse_loss(q_values.gather(1, actions.unsqueeze(1)), target_q_values.unsqueeze(1))
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Perform a soft update of the target network's weights
        for target_param, local_param in zip(self.target_net.parameters(), self.net.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.tau) + local_param.data * self.tau)

    def train(self, num_episodes):
        """Main training loop."""
        episode_rewards = []
        for i_episode in range(num_episodes):
            # Correctly unpack the return from env.reset()
            state, _ = self.env.reset()
            state = state_to_tensor(state, self.env)
            # Reset total reward for each new episode
            total_reward = 0
            terminated = False
            
            while not terminated:
                action = self.select_action(state)
                # Correctly unpack the return from env.step() and get action as int
                observation, reward, terminated, _, _ = self.env.step(action.item())
                total_reward += reward
                # Convert reward to a tensor for storage
                reward = torch.tensor([reward], dtype=torch.float32)
                
                # Handle terminal state by setting next_state to None
                if terminated:
                    next_state = None
                else:
                    next_state = state_to_tensor(observation, self.env)

                # Push the transition to memory
                self.replay_buffer.append((state, action, reward, next_state, terminated))
                state = next_state
                self.optimize_model()

            # Store the total reward for the episode
            episode_rewards.append(total_reward)
            if (i_episode + 1) % 100 == 0:
                print(f"Seed {self.seed}, Episode {i_episode+1}/{num_episodes}, Avg Reward (last 100): {np.mean(episode_rewards[-100:]):.2f}")

        # Return the list of rewards for each episode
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
        # Calculate moving average for smoother plots
        moving_avg = np.convolve(rewards, np.ones(100)/100, mode='valid')
        plt.plot(moving_avg, label=f'Seed {seed}', alpha=0.5)

    # Calculate and plot the mean reward across all seeds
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
        
    input_dim = 4
    train_env = MultiGoalCliffWalkingEnv(train=True)
    eval_env = MultiGoalCliffWalkingEnv(train=False)
    output_dim = train_env.action_space.n
    
    # --- **CORRECTED LOGIC**: Multi-Seed Training for Linear Agent ---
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
        
        # Keep track of the best model across all seeds
        current_avg_reward = np.mean(rewards[-100:])
        if current_avg_reward > best_avg_reward:
            best_avg_reward = current_avg_reward
            best_linear_model_state = copy.deepcopy(linear_net.state_dict())
            print(f"New best linear model found at seed {seed} with avg reward {best_avg_reward:.2f}")

    # Save the best performing linear model
    torch.save(best_linear_model_state, 'models/best.linear.pt')
    plot_rewards(linear_rewards_all_seeds, "Linear")
    print("Best linear model saved.")

    # --- **CORRECTED LOGIC**: Multi-Seed Training for Non-Linear Agent ---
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
    
    # Save the best performing non-linear model
    torch.save(best_nonlinear_model_state, 'models/best.nonlinear.pt')
    plot_rewards(nonlinear_rewards_all_seeds, "NonLinear")
    print("Best non-linear model saved.")

    # --- Evaluation ---
    print("\nEvaluation...")
    
    # Evaluate the best Linear Model
    linear_model = LinearDQN(input_dim, output_dim)
    linear_model.load_state_dict(torch.load('models/best.linear.pt'))
    linear_trainer = DQNTrainer(eval_env, linear_model, None)
    mean_reward, std_reward = linear_trainer.evaluate(100)
    print(f"Linear Model on Eval Env - Mean: {mean_reward:.2f}, Std: {std_reward:.2f}")

    # Evaluate the best Non-Linear Model
    nonlinear_model = NonLinearDQN(input_dim, output_dim)
    nonlinear_model.load_state_dict(torch.load('models/best.nonlinear.pt'))
    nonlinear_trainer = DQNTrainer(eval_env, nonlinear_model, None)
    mean_reward, std_reward = nonlinear_trainer.evaluate(100)
    print(f"Non-Linear Model on Eval Env - Mean: {mean_reward:.2f}, Std: {std_reward:.2f}")

if __name__ == '__main__':
    main()
