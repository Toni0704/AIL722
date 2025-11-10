import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import os
import imageio
from PIL import Image
from collections import deque
from tqdm import tqdm
import warnings

# Suppress a deprecation warning from imageio
warnings.filterwarnings("ignore", category=DeprecationWarning)

# --- Import the user-provided environment ---
from env import TreasureHunt_v2


# --- Hyperparameters ---
BATCH_SIZE = 128
GAMMA = 0.99  # Discount factor
EPS_START = 1.0  # Epsilon-greedy parameters
EPS_END = 0.05
EPS_DECAY_FACTOR = 0.995 # The "Decay Factor" from the problem
TARGET_UPDATE_FREQUENCY = 100 # How many episodes between target net updates
REPLAY_MEMORY_SIZE = 20000 # Max size of replay buffer
MIN_REPLAY_SIZE = 1000  # Min experiences to collect before training starts
LEARNING_RATE = 1e-4
NUM_EPISODES = 5000     # Total episodes to train for
MAX_STEPS_PER_EPISODE = 200 # Max steps per game

# Set device (GPU or CPU)
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")


# --- Q-Network Definition (same as in training) ---
class QNetwork(nn.Module):
    """
    Q-Network architecture as specified in Table 1.
    Input: (B, 4, 10, 10) state image
    Output: (B, 4) Q-values for each action
    """
    def __init__(self, num_actions=4):
        super(QNetwork, self).__init__()
        
        # Input shape: (B, 4, 10, 10)
        self.conv1 = nn.Conv2d(in_channels=4, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=2, padding=1)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_features=576, out_features=64)
        self.fc2 = nn.Linear(in_features=64, out_features=num_actions)

    def forward(self, x):
        """Forward pass through the network."""
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        q_values = self.fc2(x)
        return q_values


# --- DQN Agent Class (simplified for evaluation) ---
class DQNAgent:
    """DQN Agent for evaluation."""
    
    def __init__(self, num_actions):
        self.num_actions = num_actions
        self.policy_net = QNetwork(num_actions).to(device)
        self.policy_net.eval()  # Set to evaluation mode


# --- Load Trained Model ---
print("Loading trained model from models/dqn_treasure_hunt.pth...")
env = TreasureHunt_v2()
agent = DQNAgent(num_actions=env.env.num_actions)
agent.policy_net.load_state_dict(torch.load('models/dqn_treasure_hunt.pth', map_location=device))
print("Model loaded successfully!")


# --- Evaluate on 100 episodes to find best performing episode ---
print("\nEvaluating trained agent over 100 episodes to find best performance...")

eval_rewards = []
eval_trajectories = []
eval_envs = []  # Store environments to use for rendering later

for eval_ep in tqdm(range(100), desc="Evaluating"):
    eval_env = TreasureHunt_v2()
    state = eval_env.reset()
    total_reward = 0
    trajectory = []
    
    # Store initial state
    trajectory.append(state.copy())
    
    for t in range(MAX_STEPS_PER_EPISODE):
        # Convert state to tensor
        state_tensor = torch.from_numpy(state).float().to(device).unsqueeze(0)
        
        # Use trained policy (no exploration)
        with torch.no_grad():
            action = agent.policy_net(state_tensor).max(1)[1].item()
        
        # Take action
        next_state, reward = eval_env.step(action)
        total_reward += reward
        
        # Store next state
        trajectory.append(next_state.copy())
        
        state = next_state
        
        # Check for done
        ship_pos = np.unravel_index(np.argmax(next_state[3]), (10, 10))
        if ship_pos == (9, 9):
            break
    
    eval_rewards.append(total_reward)
    eval_trajectories.append(trajectory)
    eval_envs.append(eval_env)  # Keep the environment for rendering

# --- Find best episode AFTER all evaluations ---
best_episode_idx = np.argmax(eval_rewards)
best_reward = eval_rewards[best_episode_idx]

print(f"\nBest episode: {best_episode_idx + 1}/100 with reward: {best_reward:.2f}")
print(f"Mean reward over 100 episodes: {np.mean(eval_rewards):.2f} +/- {np.std(eval_rewards):.2f}")

# --- Generate GIF for best episode ---
print(f"Generating GIF for best performing episode...")
best_trajectory = eval_trajectories[best_episode_idx]
best_env = eval_envs[best_episode_idx]  # Use the actual environment from that episode

frames = []

# Create gifs directory if it doesn't exist
os.makedirs('gifs', exist_ok=True)

try:
    for state in best_trajectory:
        # Render expects the spatial state directly, not the index
        frames.append(best_env.render(state, return_image=True))
    
    # Save the GIF
    imageio.mimsave('gifs/trained_treasurehunt.gif', 
                    [Image.fromarray(frame) for frame in frames], 
                    duration=0.2)
    print(f"Best episode GIF saved to 'gifs/trained_treasurehunt.gif'")
    print(f"GIF contains {len(frames)} frames")
    
except Exception as e:
    print(f"Error generating best episode GIF: {e}")
    import traceback
    traceback.print_exc()