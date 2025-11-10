import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
import gym
import matplotlib.pyplot as plt
from collections import deque, namedtuple
from copy import deepcopy
import math  


from or_gym.envs.finance.discrete_portfolio_opt import DiscretePortfolioOptEnv

# --- Configuration ---
CONFIG = {
    # Set to 1 or 2 to match the problem task
    'task': 2,
    
    # Training parameters
    'n_episodes': 10000,       
    'batch_size': 128,         
    'gamma': 0.99,            
    'lr': 1e-4,               
    'buffer_size': 100000,    
    'target_update_freq': 100, 
    
    # Epsilon-greedy exploration
    'eps_start': 1.0,         
    'eps_end': 0.01,         
    'eps_tau': 800,           # Decay constant τ for exponential decay: ε(t) = ε_end + (ε_start - ε_end) * e^(-t/τ)
    
    # Evaluation
    'n_eval_seeds': 100,      
    
    # Network
    'hidden_dim': 128,       
}

# Set device
DEVICE = (
    torch.device("mps")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built()
    else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
)
print(f"Using device: {DEVICE}")

# --- Helper Functions ---

def map_action_to_env(discrete_action: int, num_assets: int, actions_per_asset: int) -> np.ndarray:
    """
    Maps a single discrete action integer to the 5-element env action array.
    
    The environment has 5 assets, and 5 possible actions per asset:
    {-2, -1, 0, 1, 2}. This gives 5^5 = 3125 total unique actions.
    
    We map the integer `discrete_action` (0 to 3124) to its base-5
    representation, and then shift from [0, 1, 2, 3, 4] to [-2, -1, 0, 1, 2].
    
    Args:
        discrete_action: An integer from 0 to (actions_per_asset^num_assets - 1).
        num_assets: The number of assets (e.g., 5).
        actions_per_asset: The number of choices per asset (e.g., 5).

    Returns:
        A numpy array of shape (num_assets,) with integer actions.
    """
    # 5 actions per asset: {-2, -1, 0, 1, 2}
    # We map 0 -> -2, 1 -> -1, 2 -> 0, 3 -> 1, 4 -> 2
    action_map_offset = actions_per_asset // 2 # This is 2
    
    env_action = np.zeros(num_assets, dtype=np.int32)
    temp_action = discrete_action
    
    for i in range(num_assets):
        # Get the action for this asset
        mapped_val = temp_action % actions_per_asset
        # Convert from [0, 4] to [-2, 2]
        env_action[i] = mapped_val - action_map_offset
        # Move to the next "digit"
        temp_action //= actions_per_asset
        
    # The loop fills it in reverse, so we flip it.
    return np.flip(env_action)

def calculate_wealth(state: np.ndarray, num_assets: int) -> float:
    """
    Calculates the total portfolio wealth from a given state.
    
    State format from env: 
    [cash, p1, p2, p3, p4, p5, h1, h2, h3, h4, h5, step_count]
    """
    cash = state[0]
    prices = state[1 : 1 + num_assets]
    holdings = state[1 + num_assets : 1 + 2 * num_assets]
    
    total_wealth = cash + np.dot(prices, holdings)
    return total_wealth

# --- Replay Buffer ---

# A transition is a named tuple representing a single transition in our environment
Transition = namedtuple('Transition',
                        ('state', 'action', 'reward', 'next_state', 'done'))

class ReplayBuffer:
    """A simple replay buffer using collections.deque."""
    def __init__(self, capacity: int, batch_size: int):
        self.memory = deque([], maxlen=capacity)
        self.batch_size = batch_size

    def add(self, *args):
        """Add a new experience to memory."""
        self.memory.append(Transition(*args))

    def sample(self):
        """Randomly sample a batch of experiences from memory."""
        transitions = random.sample(self.memory, self.batch_size)
        batch = Transition(*zip(*transitions))

        # Convert to tensors
        states = torch.from_numpy(np.vstack(batch.state)).float().to(DEVICE)
        actions = torch.cat(batch.action).to(DEVICE)
        rewards = torch.from_numpy(np.vstack(batch.reward)).float().to(DEVICE)
        next_states = torch.from_numpy(np.vstack(batch.next_state)).float().to(DEVICE)
        dones = torch.from_numpy(np.vstack(batch.done).astype(np.uint8)).float().to(DEVICE)
        
        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        """Return the current size of internal memory."""
        return len(self.memory)

# --- Q-Network Model ---

class QNetwork(nn.Module):
    """
    DQN Network: A simple 3-layer MLP.
    It takes the state as input and outputs Q-values for each discrete action.
    """
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# --- DQN Agent Logic ---

def select_action(state: np.ndarray, 
                  policy_net: QNetwork, 
                  epsilon: float, 
                  n_actions: int) -> torch.Tensor:
    """
    Selects an action using an epsilon-greedy policy.
    """
    sample = random.random()
    if sample > epsilon:
        # Exploit: Choose the best action from the policy network
        with torch.no_grad():
            state_tensor = torch.from_numpy(state).float().to(DEVICE).unsqueeze(0)
            q_values = policy_net(state_tensor)
            # .max(1) returns (values, indices) at dimension 1
            return q_values.max(1)[1].view(1, 1)
    else:
        # Explore: Choose a random action
        return torch.tensor([[random.randrange(n_actions)]], device=DEVICE, dtype=torch.long)

def optimize_model(buffer: ReplayBuffer,
                   policy_net: QNetwork,
                   target_net: QNetwork,
                   optimizer: optim.Optimizer,
                   gamma: float):
    """
    Performs one step of optimization on the policy network.
    """
    if len(buffer) < buffer.batch_size:
        return None  # Not enough samples in buffer yet

    # Sample a batch from the replay buffer
    states, actions, rewards, next_states, dones = buffer.sample()

    # --- Compute Q(s, a) ---
    q_values_all = policy_net(states)
    q_values = q_values_all.gather(1, actions)

    # --- Compute V(s') ---
    with torch.no_grad():
        next_q_values_all = target_net(next_states)
        next_q_values = next_q_values_all.max(1)[0].unsqueeze(1)
    
    # --- Compute the expected Q-value (TD Target) ---
    # y = r + gamma * V(s')
    expected_q_values = rewards + (gamma * next_q_values * (1 - dones))

    # --- Compute Loss ---
    loss = F.smooth_l1_loss(q_values, expected_q_values)

    # --- Optimize the model ---
    optimizer.zero_grad()
    loss.backward()
    # Gradient clipping to prevent exploding gradients
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
    optimizer.step()
    
    return loss.item()

# --- Training ---

def train():
    """Main training loop."""
    
    # Initialize environment
    env = DiscretePortfolioOptEnv()
    
    # --- Get state and action dimensions ---
    # State: [cash, 5_prices, 5_holdings, step_count]
    # The env code `_RESET` and `_update_state` shows 1 + 5 + 5 + 1 = 12
    state_dim = 12
    
    # Action: 5 actions {-2, -1, 0, 1, 2} for 5 assets
    num_assets = 5
    actions_per_asset = 5
    action_dim = actions_per_asset ** num_assets  # 5^5 = 3125
    
    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    
    # Initialize networks
    policy_net = QNetwork(state_dim, action_dim, CONFIG['hidden_dim']).to(DEVICE)
    target_net = QNetwork(state_dim, action_dim, CONFIG['hidden_dim']).to(DEVICE)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()  # Target network is only for evaluation

    # Initialize optimizer and buffer
    optimizer = optim.Adam(policy_net.parameters(), lr=CONFIG['lr'])
    buffer = ReplayBuffer(CONFIG['buffer_size'], CONFIG['batch_size'])

    # Training trackers
    all_episode_losses = []
    all_episode_final_wealths = []
    steps_done = 0  # Total steps across all episodes for epsilon decay

    print(f"--- Starting Training for Task {CONFIG['task']} ---")

    for i_episode in range(CONFIG['n_episodes']):
        state = env.reset()
        current_episode_loss = 0
        steps_in_episode = 0
        
        # Calculate epsilon using exponential decay: ε(t) = ε_end + (ε_start - ε_end) * e^(-t/τ)
        epsilon = CONFIG['eps_end'] + (CONFIG['eps_start'] - CONFIG['eps_end']) * \
                  math.exp(-steps_done / CONFIG['eps_tau'])

        while True:
            # Select and perform an action
            discrete_action_tensor = select_action(state, policy_net, epsilon, action_dim)
            discrete_action = discrete_action_tensor.item()
            env_action = map_action_to_env(discrete_action, num_assets, actions_per_asset)

            # --- Calculate reward based on the task ---
            # wealth_before = calculate_wealth(state, num_assets)
            
            # Take step in environment
            next_state, env_reward, done, _ = env.step(env_action)
            
            wealth_after = calculate_wealth(next_state, num_assets)

            if CONFIG['task'] == 1:
                # Task 1: Reward is 0 until the final step, 
                # where it's the total final wealth.
                reward = env_reward
            else:
                # Task 2: Reward at each step is prioritized
                reward = wealth_after
            
            # Store the transition in the replay buffer
            buffer.add(state, discrete_action_tensor, reward, next_state, done)

            # Move to the next state
            state = next_state
            steps_done += 1  # Increment total steps for epsilon decay

            # Perform one step of optimization
            loss = optimize_model(buffer, policy_net, target_net, optimizer, CONFIG['gamma'])
            
            if loss is not None:
                current_episode_loss += loss
                steps_in_episode += 1

            if done:
                break
        
        # --- End of Episode ---
        
        # Update target network
        if i_episode % CONFIG['target_update_freq'] == 0:
            target_net.load_state_dict(policy_net.state_dict())
            
        # Logging
        avg_loss = current_episode_loss / steps_in_episode if steps_in_episode > 0 else 0
        all_episode_losses.append(avg_loss)
        
        # For Task 1, `wealth_after` is the final wealth.
        # For Task 2, `wealth_after` is also the final wealth.
        all_episode_final_wealths.append(wealth_after)
        
        if (i_episode + 1) % 50 == 0:
            print(f"Episode {i_episode+1}/{CONFIG['n_episodes']} | "
                  f"Avg Loss: {avg_loss:.4f} | "
                  f"Final Wealth: {wealth_after:.2f} | "
                  f"Epsilon: {epsilon:.3f}")

    print("--- Training Complete ---")
    
    # Return trained policy network and loss history
    return policy_net, all_episode_losses

# --- Evaluation ---

def evaluate(policy_net: QNetwork, n_seeds: int):
    """
    Evaluates the trained policy network over multiple seeds.
    """
    print(f"--- Starting Evaluation on {n_seeds} seeds ---")
    
    # Create a fresh environment for evaluation
    eval_env = DiscretePortfolioOptEnv()
    num_assets = eval_env.num_assets
    actions_per_asset = 5
    action_dim = actions_per_asset ** num_assets

    # Set network to evaluation mode (e.g., disables dropout)
    policy_net.eval()
    
    # Store wealth over time for all seeds
    # Shape: (n_seeds, n_steps + 1) -> +1 to include initial wealth
    all_seed_wealths = []

    for seed in range(n_seeds):
        eval_env.seed(seed)
        state = eval_env.reset()
        
        wealth_over_time = []
        wealth_over_time.append(calculate_wealth(state, num_assets))
        
        while True:
            # Always choose the best action (no exploration)
            with torch.no_grad():
                state_tensor = torch.from_numpy(state).float().to(DEVICE).unsqueeze(0)
                q_values = policy_net(state_tensor)
                discrete_action = q_values.max(1)[1].item()
            
            # Map to environment action
            env_action = map_action_to_env(discrete_action, num_assets, actions_per_asset)
            
            # Take step
            next_state, _, done, _ = eval_env.step(env_action)
            state = next_state
            
            # Record wealth
            wealth_over_time.append(calculate_wealth(state, num_assets))
            
            if done:
                break
        
        all_seed_wealths.append(wealth_over_time)

    print("--- Evaluation Complete ---")
    
    # Set network back to training mode
    policy_net.train()
    
    return np.array(all_seed_wealths)

# --- Plotting and Reporting ---

def plot_and_report(eval_wealth_data: np.ndarray, train_losses: list):
    """
    Generates plots and prints final reports.
    
    Args:
        eval_wealth_data: Numpy array of shape (n_seeds, n_steps + 1)
        train_losses: List of average loss per episode
    """
    
    # --- Plot 1: Training Loss ---
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title("Training Loss vs. Episode")
    plt.xlabel("Episode")
    plt.ylabel("Average Loss")
    plt.grid(True)
    
    # --- Plot 2: Portfolio Wealth (Evaluation) ---
    plt.subplot(1, 2, 2)
    
    # Calculate mean and standard deviation across all seeds
    mean_wealth = np.mean(eval_wealth_data, axis=0)
    std_wealth = np.std(eval_wealth_data, axis=0)
    
    steps = np.arange(len(mean_wealth)) # Should be 0 to 10
    
    plt.plot(steps, mean_wealth, label=f"Mean Wealth (Task {CONFIG['task']})")
    plt.fill_between(steps, 
                     mean_wealth - std_wealth, 
                     mean_wealth + std_wealth, 
                     alpha=0.2, 
                     label="Mean +/- 1 Std Dev")
    
    plt.title(f"Portfolio Wealth Over Time ({CONFIG['n_eval_seeds']} seeds)")
    plt.xlabel("Time Step")
    plt.ylabel("Portfolio Wealth")
    plt.xticks(steps)
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(f"dqn_task_{CONFIG['task']}_results.png")
    print(f"Results plot saved to 'dqn_task_{CONFIG['task']}_results.png'")
    plt.show()
    
    # --- Final Reporting ---
    print("\n--- Evaluation Report ---")
    
    # Report mean total wealth at the end (step 10)
    final_wealths = eval_wealth_data[:, -1]
    mean_final_wealth = np.mean(final_wealths)
    std_final_wealth = np.std(final_wealths)
    print(f"Mean total wealth at end (t=10): {mean_final_wealth:.2f}")
    print(f"Std dev of total wealth at end (t=10): {std_final_wealth:.2f}")
    
    # Report mean (over all time steps and seeds)
    mean_wealth_all_steps = np.mean(eval_wealth_data)
    std_wealth_all_steps = np.std(eval_wealth_data)
    
    # Report ratio of mean to std-dev
    ratio = mean_wealth_all_steps / std_wealth_all_steps
    print(f"\nMean (over all time steps and seeds): {mean_wealth_all_steps:.2f}")
    print(f"Standard deviation (over all time steps and seeds): {std_wealth_all_steps:.2f}")
    print(f"Ratio of Mean / Std-Dev: {ratio:.2f}")

# --- Main execution ---

if __name__ == "__main__":
    
    # 1. Train the agent
    trained_policy_net, training_losses = train()
    
    # --- Save the model ---
    task_num = CONFIG['task']
    model_filename = f"dqn_task_{task_num}_model.pth"
    torch.save(trained_policy_net.state_dict(), model_filename)
    print(f"--- Model for Task {task_num} saved to {model_filename} ---")
    
    # 2. Evaluate the trained agent
    # We create a deepcopy of the net to ensure no further training
    eval_net = deepcopy(trained_policy_net)
    wealth_data = evaluate(eval_net, CONFIG['n_eval_seeds'])
    
    # 3. Plot results and print report
    plot_and_report(wealth_data, training_losses)