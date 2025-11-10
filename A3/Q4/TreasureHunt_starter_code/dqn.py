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
import matplotlib.pyplot as plt 

# Suppress a deprecation warning from imageio
warnings.filterwarnings("ignore", category=DeprecationWarning)

from env import TreasureHunt_v2


# --- Hyperparameters ---
BATCH_SIZE = 128
GAMMA = 0.99  # Discount factor
EPS_START = 1.0  
EPS_END = 0.05
# EPS_DECAY_FACTOR = 0.995
TARGET_UPDATE_FREQUENCY = 100 
REPLAY_MEMORY_SIZE = 20000 
MIN_REPLAY_SIZE = 1000  
NUM_EPISODES = 20000     
MAX_STEPS_PER_EPISODE = 500 

# Set device (GPU or CPU)
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Using device: {device}")


# --- Task 2: Replay Buffer ---
class ReplayBuffer:
    """A simple FIFO experience replay buffer."""
    def __init__(self, capacity):
        # Use deque for efficient (append/pop) operations
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """Save a transition (s, a, r, s', done) tuple."""
        # Note: We store data as numpy arrays on CPU
        # We will convert them to tensors on device during sampling
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """Randomly sample a batch of transitions from memory."""
        transitions = random.sample(self.memory, batch_size)
        
        # Unzip transitions into separate lists
        states, actions, rewards, next_states, dones = zip(*transitions)
        
        # Convert to numpy arrays before converting to tensors
        states = np.array(states)
        actions = np.array(actions)
        rewards = np.array(rewards)
        next_states = np.array(next_states)
        dones = np.array(dones)

        # Convert to tensors on the correct device
        # Note: env state is boolean, convert to float for network
        states_t = torch.from_numpy(states).float().to(device)
        # Actions are indices, need to be LongTensor and shaped for gather()
        actions_t = torch.from_numpy(actions).long().to(device).unsqueeze(1)
        rewards_t = torch.from_numpy(rewards).float().to(device).unsqueeze(1)
        next_states_t = torch.from_numpy(next_states).float().to(device)
        # Dones are boolean, convert to float for calculations
        dones_t = torch.from_numpy(dones).float().to(device).unsqueeze(1)
        
        return states_t, actions_t, rewards_t, next_states_t, dones_t

    def __len__(self):
        """Return the current size of the memory."""
        return len(self.memory)


# --- Task 1: Q-Network Implementation ---
class QNetwork(nn.Module):
    """
    Q-Network architecture as specified in Table 1.
    Input: (B, 4, 10, 10) state image
    Output: (B, 4) Q-values for each action
    """
    def __init__(self, num_actions=4):
        super(QNetwork, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels=4, out_channels=64, kernel_size=3, stride=1, padding=1)
        
        self.conv2 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=2, padding=1)
        
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=2, padding=1)
        
        self.flatten = nn.Flatten()
        
        self.fc1 = nn.Linear(in_features=576, out_features=64)
        
        self.fc2 = nn.Linear(in_features=64, out_features=num_actions)

    def forward(self, x):
        """Forward pass through the network."""
        # Apply conv layers with ReLU activation
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        
        # Flatten
        x = self.flatten(x)
        
        # Apply FC layers
        x = F.relu(self.fc1(x))
        
        # Final output layer (no activation)
        # These are the raw Q-values
        q_values = self.fc2(x)
        return q_values


# --- DQN Agent (combining Tasks 1, 2, 3) ---
class DQNAgent:
    """DQN Agent that interacts with the environment."""
    
    def __init__(self, num_actions):
        self.num_actions = num_actions
        
        # Initialize policy and target networks
        self.policy_net = QNetwork(num_actions).to(device)
        self.target_net = QNetwork(num_actions).to(device)
        
        # Copy policy net weights to target net
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Set target net to evaluation mode
        
        # Setup optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)
        
        # Initialize replay memory
        self.memory = ReplayBuffer(REPLAY_MEMORY_SIZE)

    # --- Task 3: Exploration Tradeoff ---
    def select_action(self, state_tensor, episode_num):
        """
        Selects an action using an epsilon-greedy policy.
        state_tensor: A (1, 4, 10, 10) tensor on the correct device.
        """
        # Calculate epsilon based on the formula: eps = max(eps_start * (Decay Factor)^episode, eps_end)
        # epsilon = max(EPS_END, EPS_START * (EPS_DECAY_FACTOR ** episode_num))
        
        # Your code used linear decay, so I will keep it:
        c = (EPS_START-EPS_END)/NUM_EPISODES
        epsilon = max(EPS_END, EPS_START - c*episode_num) # <-- MODIFIED: Ensure epsilon doesn't drop below EPS_END
        
        if random.random() > epsilon:
            # Exploit: Choose the best action from the policy network
            with torch.no_grad():
                # Get Q-values, find the action (index) with the max Q-value
                # .max(1) returns (values, indices) along dimension 1
                action = self.policy_net(state_tensor).max(1)[1].view(1, 1)
                return action
        else:
            # Explore: Choose a random action
            action = random.randrange(self.num_actions)
            return torch.tensor([[action]], device=device, dtype=torch.long)

    def train_step(self):
        """Performs a single step of training on a batch from the replay buffer."""
        # Don't train if the buffer doesn't have enough samples
        if len(self.memory) < BATCH_SIZE:
            return

        # Sample a batch from memory
        states, actions, rewards, next_states, dones = self.memory.sample(BATCH_SIZE)

        # --- Calculate Q(s, a) ---
        current_q_values = self.policy_net(states).gather(1, actions)

        # --- Calculate Target Y = r + gamma * max_a'(Q_target(s', a')) ---
        with torch.no_grad():
            next_state_q_values = self.target_net(next_states).max(1)[0].unsqueeze(1)
        
        # 2. If next_state is terminal (done=True), its Q-value is 0
        # (1 - dones) will be 0 if done, 1 otherwise
        next_state_q_values = next_state_q_values * (1 - dones)

        # 3. Calculate the full target value
        expected_q_values = rewards + (GAMMA * next_state_q_values)

        # --- Compute Loss ---
        loss = F.smooth_l1_loss(current_q_values, expected_q_values)

        # --- Optimize the Model ---
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping to prevent exploding gradients
        for param in self.policy_net.parameters():
            param.grad.data.clamp_(-1, 1)
        self.optimizer.step()


# --- Task 4: Visualisation ---
def generate_trajectory_gif(agent, env, filename, mode='trained', num_steps=100):
    """
    Generates a GIF of an agent playing one episode.
    
    agent: The DQNAgent to use.
    env: The TreasureHunt_v2 environment.
    filename: The path to save the GIF.
    mode: 'trained' (epsilon=0) or 'random' (epsilon=1).
    """
    print(f"Generating GIF: {filename} (mode: {mode})")
    frames = []
    
    try:
        state = env.reset() # state is (4, 10, 10) spatial array
        frames.append(env.render(state, return_image=True))
        
        for t in range(num_steps):
            # Convert state to tensor
            state_tensor = torch.from_numpy(state).float().to(device).unsqueeze(0)
            
            if mode == 'trained':
                # Exploit: Always choose the best action
                with torch.no_grad():
                    action = agent.policy_net(state_tensor).max(1)[1].item()
            else:
                # Explore: Always choose a random action
                action = random.randrange(env.env.num_actions)
                
            # Take step in the environment
            next_state, reward = env.step(action)
            
            # Render the new frame
            # env.render (TreasureHunt_v2.render) expects the spatial state array
            frames.append(env.render(next_state, return_image=True))
            
            state = next_state
            
            # Check for "done" state (ship at fort)
            # The env makes (9,9) a terminal state
            ship_pos = np.unravel_index(np.argmax(state[3]), (10, 10))
            if ship_pos == (9, 9):
                print("Reached fort, ending GIF generation.")
                break
                
        # Save the GIF
        # Use PIL.Image.fromarray to convert numpy arrays to PIL Images
        imageio.mimsave(filename, [Image.fromarray(frame) for frame in frames], duration=0.2)
        
    except FileNotFoundError as e:
        print("\n" + "="*50)
        print(f"ERROR: Could not generate GIF. Missing image file: {e.fileName}")
        print("Please ensure the 'images/' folder exists and contains all required .png files (ship.png, fort.png, etc.)")
        print("="*50 + "\n")
    except Exception as e:
        print(f"\nAn error occurred during GIF generation: {e}")
        print("Please ensure the 'images/' folder is set up correctly.\n")


# --- NEW: Plotting Function ---
def plot_learning_curve(rewards, filename, window_size=100):
    """
    Plots the episode rewards and their moving average, saving the plot to a file.
    """
    print(f"Generating learning curve plot: {filename}")
    
    # Create the plot
    plt.figure(figsize=(12, 6))
    plt.title('DQN Learning Curve: Episode Reward over Time')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    
    # Plot the raw episode rewards (with transparency)
    plt.plot(rewards, label='Raw Episode Reward', alpha=0.4, color='blue')
    
    # Calculate and plot the moving average
    if len(rewards) >= window_size:
        # 'valid' mode means the convolution is only computed where the signals fully overlap
        moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
        
        # Adjust x-axis for the moving average (it starts after 'window_size-1' episodes)
        moving_avg_x = np.arange(window_size - 1, len(rewards))
        
        plt.plot(moving_avg_x, moving_avg, label=f'Moving Average (Window {window_size})', color='red', linewidth=2)
    
    plt.legend()
    plt.grid(True)
    
    # Save the plot to the specified file
    plt.savefig(filename)
    plt.close() # Close the figure to free up memory


# --- Main Training and Evaluation Block ---
if __name__ == "__main__":
    
    # Create directories for models and GIFs
    os.makedirs('models', exist_ok=True)
    os.makedirs('gifs', exist_ok=True)

    env = TreasureHunt_v2()
    
    # Initialize environment and agent
    # ---
    # This assumes 'env.py' is in the same directory and defines TreasureHunt_v2
    # If not, this will fail. For demonstration, I'm creating a placeholder
    # In your actual use, you must uncomment:
    # from env import TreasureHunt_v2
    # ---
    

    agent = DQNAgent(num_actions=env.env.num_actions)
    
    # --- Pre-fill Replay Buffer ---
    print(f"Pre-filling replay buffer with {MIN_REPLAY_SIZE} random steps...")
    state = env.reset()
    for _ in tqdm(range(MIN_REPLAY_SIZE)):
        action = random.randrange(env.env.num_actions)
        next_state, reward = env.step(action)
        
        # Manually check for 'done' state
        ship_pos = np.unravel_index(np.argmax(next_state[3]), (10, 10))
        done = (ship_pos == (9, 9))
        
        agent.memory.push(state, action, reward, next_state, done)
        
        # Reset if done
        state = env.reset() if done else next_state
        
    print("Pre-filling complete. Starting training...")
    
    # --- Main Training Loop ---
    episode_rewards = []
    pbar = tqdm(range(NUM_EPISODES), desc="Training", unit="ep")
    
    for episode in pbar:
        state = env.reset()
        total_reward = 0
        
        for t in range(MAX_STEPS_PER_EPISODE):
            # Convert state to tensor for the agent
            state_tensor = torch.from_numpy(state).float().to(device).unsqueeze(0)
            
            # Select action using epsilon-greedy
            action_tensor = agent.select_action(state_tensor, episode)
            action = action_tensor.item()
            
            # Take action
            next_state, reward = env.step(action)
            total_reward += reward
            
            # Check for 'done'
            ship_pos = np.unravel_index(np.argmax(next_state[3]), (10, 10))
            done = (ship_pos == (9, 9))
            
            # Store transition in replay buffer
            agent.memory.push(state, action, reward, next_state, done)
            
            state = next_state
            
            # Perform one training step
            agent.train_step()
            
            if done:
                break
                
        episode_rewards.append(total_reward)
        
        # --- Update Target Network (Task 1) ---
        # Copy weights from policy_net to target_net
        if episode % TARGET_UPDATE_FREQUENCY == 0:
            agent.target_net.load_state_dict(agent.policy_net.state_dict())
        
        # Calculate current epsilon for display (using your linear decay)
        epsilon = max(EPS_END, EPS_START - ((EPS_START-EPS_END)/NUM_EPISODES) * episode)
        
        # Update progress bar
        if len(episode_rewards) >= 100:
            avg_reward_100 = np.mean(episode_rewards[-100:])
            pbar.set_postfix({
                'Reward': f'{total_reward:.1f}',
                'Avg100': f'{avg_reward_100:.2f}',
                'ε': f'{epsilon:.3f}'
            })
        else:
            pbar.set_postfix({
                'Reward': f'{total_reward:.1f}',
                'ε': f'{epsilon:.3f}'
            })
            
        # Log progress every 100 episodes
        if episode % 100 == 0 and episode > 0:
            avg_reward = np.mean(episode_rewards[-100:])
            print(f"\nEpisode {episode}/{NUM_EPISODES} | Avg. Reward (last 100): {avg_reward:.2f}")

    pbar.close()
    print("\nTraining complete.")
    
    # --- Save the Model (Task 1) ---
    model_path = 'models/dqn_treasure_hunt.pth'
    torch.save(agent.policy_net.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    # --- NEW: Generate and Save Learning Curve Plot ---
    plot_learning_curve(episode_rewards, 'gifs/learning_curve.png')
    print("Learning curve saved to 'gifs/learning_curve.png'")
    # --------------------------------------------------

    # --- Generate Visualizations (Task 4) ---
    
    # 1. Generate random_treasurehunt.gif
    # We create a fresh environment and agent to ensure it's purely random
    print("Generating random trajectory GIF...")
    
    # Re-initialize the environment to use the 'real' one for the GIF
    random_env = TreasureHunt_v2()

    random_agent = DQNAgent(num_actions=random_env.env.num_actions) # Fresh, untrained agent
    generate_trajectory_gif(random_agent, random_env, 'gifs/random_treasurehunt.gif', mode='random')
    
    # 2. Generate trained_treasurehunt.gif
    # We use the agent we just trained
    print("Generating trained trajectory GIF...")
    generate_trajectory_gif(agent, env, 'gifs/trained_treasurehunt.gif', mode='trained')
    
    print("\nAll tasks complete. Model saved to 'models/' and GIFs/plot saved to 'gifs/'.")