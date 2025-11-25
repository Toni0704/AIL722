import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributions as distributions
import numpy as np
import matplotlib.pyplot as plt
import os

# --- Configuration ---
ENV_NAME = "InvertedPendulum-v4"
GAMMA = 0.99
LR_POLICY = 1e-3
LR_VALUE = 1e-3
HIDDEN_SIZE = 64
TARGET_REWARD_MIN = 450  # Assignment requires 400-500
TARGET_REWARD_MAX = 500
MAX_EPISODES_TRAIN = 2000 # Safety limit
SEEDS = [42] # For reproducibility

# Ensure plots directory exists
os.makedirs("plots", exist_ok=True)
os.makedirs("models", exist_ok=True)

# --- Networks ---

class PolicyNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, HIDDEN_SIZE)
        self.fc2 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.fc_mean = nn.Linear(HIDDEN_SIZE, output_dim)
        # Learnable log_std for continuous action space
        self.log_std = nn.Parameter(torch.zeros(output_dim))
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        mean = self.fc_mean(x)
        std = self.log_std.exp().expand_as(mean)
        return mean, std

class ValueNetwork(nn.Module):
    def __init__(self, input_dim):
        super(ValueNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, HIDDEN_SIZE)
        self.fc2 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.fc_val = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc_val(x)

# --- Agent Class ---

class ReinforceAgent:
    def __init__(self, obs_dim, act_dim, baseline_type="no_baseline"):
        self.baseline_type = baseline_type
        self.policy = PolicyNetwork(obs_dim, act_dim)
        self.optimizer_policy = optim.Adam(self.policy.parameters(), lr=LR_POLICY)
        
        self.value_net = None
        self.optimizer_value = None
        
        if baseline_type == "value_function":
            self.value_net = ValueNetwork(obs_dim)
            self.optimizer_value = optim.Adam(self.value_net.parameters(), lr=LR_VALUE)

    def get_action(self, state):
        state_t = torch.FloatTensor(state).unsqueeze(0)
        mean, std = self.policy(state_t)
        dist = distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action.detach().numpy()[0], log_prob

    def compute_returns(self, rewards):
        """Computes rewards-to-go or total returns based on logic needed."""
        returns = []
        R = 0
        for r in reversed(rewards):
            R = r + GAMMA * R
            returns.insert(0, R)
        return torch.tensor(returns, dtype=torch.float32)

    def update(self, trajectories):
        """
        Standard REINFORCE update.
        trajectories: list of (states, log_probs, rewards)
        """
        # Flatten data for batch processing
        all_loss = []
        all_value_loss = []
        
        # Calculate batch average return for "average_reward" baseline
        batch_total_returns = [sum(t['rewards']) for t in trajectories]
        batch_mean_return = np.mean(batch_total_returns)

        for traj in trajectories:
            states = torch.FloatTensor(np.array(traj['states']))
            actions = torch.FloatTensor(np.array(traj['actions']))
            rewards = traj['rewards']
            
            # Re-compute log_probs to ensure graph connectivity if needed, 
            # though usually we can just accumulate loss. 
            # Ideally, we pass states through policy again to get gradient.
            mean, std = self.policy(states)
            dist = distributions.Normal(mean, std)
            log_probs = dist.log_prob(actions).sum(dim=-1)
            
            G = self.compute_returns(rewards)
            
            # --- BASELINE LOGIC ---
            if self.baseline_type == "no_baseline":
                # Use Total Return G_0 for all steps (simplest interpretation of 'No Baseline')
                # Or Return-to-go. The prompt implies "No Baseline" uses the raw return.
                # Standard REINFORCE often uses G_t (reward-to-go), but "No Baseline" 
                # strictly implies weighting by the total trajectory return or G_t.
                # We will use G_t (Reward-to-go) as the raw signal, as strictly using G_0 
                # is mathematically valid but very high variance. 
                # However, strictly speaking, "Reward-to-go" is listed as a SEPARATE baseline.
                # Therefore:
                # 1. No Baseline: Weight = Total Return (Sum of all rewards in episode)
                # 3. Reward-to-go: Weight = Sum of future rewards
                
                total_return = G[0] # G_0
                advantages = total_return.expand_as(G) 

            elif self.baseline_type == "avg_reward":
                # Target = Total Return - Average Batch Return
                total_return = G[0]
                advantages = (total_return - batch_mean_return).expand_as(G)

            elif self.baseline_type == "reward_to_go":
                # Target = G_t
                advantages = G

            elif self.baseline_type == "value_function":
                # Target = G_t - V(s_t)
                values = self.value_net(states).squeeze()
                advantages = G - values.detach() # Detach V to not prop grad through V here
                
                # Value update
                value_loss = nn.MSELoss()(values, G)
                all_value_loss.append(value_loss)
            
            else:
                raise ValueError(f"Unknown baseline type: {self.baseline_type}")

            # Normalize advantages for stability (optional, but standard practice)
            # For this assignment's "Variance Analysis", we normally SHOULD NOT normalize 
            # if we want to observe raw variance, but it helps training.
            # We will skip normalization to strictly follow the "raw" variance impact.
            
            # Policy Loss: - sum( log_prob * advantage )
            loss = -(log_probs * advantages).sum()
            all_loss.append(loss)

        # Update Policy
        self.optimizer_policy.zero_grad()
        policy_loss = torch.stack(all_loss).mean()
        policy_loss.backward()
        self.optimizer_policy.step()

        # Update Value Function (if applicable)
        if self.baseline_type == "value_function":
            self.optimizer_value.zero_grad()
            v_loss = torch.stack(all_value_loss).mean()
            v_loss.backward()
            self.optimizer_value.step()

        return batch_mean_return

    def save(self, filename):
        torch.save(self.policy.state_dict(), f"models/{filename}_policy.pth")
        if self.value_net:
            torch.save(self.value_net.state_dict(), f"models/{filename}_value.pth")

    def load(self, filename):
        self.policy.load_state_dict(torch.load(f"models/{filename}_policy.pth"))
        self.policy.eval() # Set to eval mode for inference
        if self.value_net:
            self.value_net.load_state_dict(torch.load(f"models/{filename}_value.pth"))
            self.value_net.eval()

# --- Workflow Functions ---

def train_agent(baseline_type):
    print(f"\nTraining Agent with baseline: {baseline_type}")
    env = gym.make(ENV_NAME)
    agent = ReinforceAgent(env.observation_space.shape[0], env.action_space.shape[0], baseline_type)
    
    rewards_history = []
    
    for episode in range(MAX_EPISODES_TRAIN):
        state, _ = env.reset()
        done = False
        trajectory = {'states': [], 'actions': [], 'rewards': []}
        
        while not done:
            action, _ = agent.get_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            trajectory['states'].append(state)
            trajectory['actions'].append(action)
            trajectory['rewards'].append(reward)
            state = next_state
            
        # Update immediately after every batch of trajectories? 
        # REINFORCE is usually episodic. We can update every episode or small batch.
        # We'll update every episode for simplicity here, or batch 5 for stability.
        # Let's do batch size 1 to keep it pure REINFORCE.
        agent.update([trajectory])
        
        total_reward = sum(trajectory['rewards'])
        rewards_history.append(total_reward)
        
        # Check stopping condition: avg over last 100 episodes
        if len(rewards_history) >= 100:
            avg_100 = np.mean(rewards_history[-100:])
            if episode % 10 == 0:
                print(f"Episode {episode}, Avg Reward (last 100): {avg_100:.2f}")
            
            if TARGET_REWARD_MIN <= avg_100 <= TARGET_REWARD_MAX:
                print(f"-> Target reached at episode {episode} with reward {avg_100:.2f}")
                agent.save(baseline_type)
                return agent
                
    agent.save(baseline_type)
    return agent

def collect_trajectories(agent, count=500):
    print(f"Collecting {count} trajectories...")
    env = gym.make(ENV_NAME)
    trajectories = []
    
    with torch.no_grad(): # No gradients needed during collection
        for _ in range(count):
            state, _ = env.reset()
            done = False
            traj = {'states': [], 'actions': [], 'rewards': []}
            while not done:
                state_t = torch.FloatTensor(state).unsqueeze(0)
                mean, std = agent.policy(state_t)
                action = distributions.Normal(mean, std).sample() # Sample action
                
                next_state, reward, terminated, truncated, _ = env.step(action.numpy()[0])
                done = terminated or truncated
                
                traj['states'].append(state)
                traj['actions'].append(action.numpy()[0])
                traj['rewards'].append(reward)
                state = next_state
            trajectories.append(traj)
    return trajectories

def compute_gradient_norm(agent, trajectories, baseline_type):
    """
    Computes the gradient norm for a batch of trajectories WITHOUT updating.
    """
    # We must zero grad first
    agent.optimizer_policy.zero_grad()
    
    # Calculate Mean Return of THIS batch for Avg Reward Baseline
    batch_total_returns = [sum(t['rewards']) for t in trajectories]
    batch_mean_return = np.mean(batch_total_returns)
    
    all_loss = []
    
    for traj in trajectories:
        states = torch.FloatTensor(np.array(traj['states']))
        actions = torch.FloatTensor(np.array(traj['actions']))
        rewards = traj['rewards']
        
        # Forward pass to track gradients
        mean, std = agent.policy(states)
        dist = distributions.Normal(mean, std)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        
        G = agent.compute_returns(rewards)
        
        if baseline_type == "no_baseline":
            advantages = G[0].expand_as(G) # G_0
        elif baseline_type == "avg_reward":
            advantages = (G[0] - batch_mean_return).expand_as(G)
        elif baseline_type == "reward_to_go":
            advantages = G
        elif baseline_type == "value_function":
            # Using the frozen value net
            with torch.no_grad():
                values = agent.value_net(states).squeeze()
            advantages = G - values
        else:
            raise ValueError(f"Unknown baseline type: {baseline_type}")
            
        loss = -(log_probs * advantages).sum()
        all_loss.append(loss)
        
    # Backward pass to populate .grad fields
    final_loss = torch.stack(all_loss).mean()
    final_loss.backward()
    
    # Compute L2 norm of all policy gradients
    total_norm = 0.0
    for p in agent.policy.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5

# --- Main Execution ---

if __name__ == "__main__":
    baselines = ["no_baseline", "avg_reward", "reward_to_go", "value_function"]
    sample_sizes = [20, 30, 40, 50, 60, 70, 80, 90, 100]
    
    results = {}

    # 1. Train and Collect
    all_trajectories = {}
    
    for b_type in baselines:
        # Step 1: Train
        # Check if model exists to save time (optional, remove check to retrain always)
        agent = train_agent(b_type)
        
        # Step 2: Collect 500 fixed trajectories
        # Important: Agent params are now frozen implicitly as we won't call update()
        trajs = collect_trajectories(agent, count=500)
        all_trajectories[b_type] = trajs
        
        # Initialize result storage
        results[b_type] = {'means': [], 'stds': []}
        
        # Steps 3 & 4: Gradient Estimation
        print(f"Analyzing gradients for {b_type}...")
        
        for N in sample_sizes:
            grad_norms = []
            for _ in range(10): # 10 repetitions
                # Randomly sample N trajectories
                indices = np.random.choice(len(trajs), N, replace=False)
                sample_batch = [trajs[i] for i in indices]
                
                # Compute gradient estimate
                norm = compute_gradient_norm(agent, sample_batch, b_type)
                grad_norms.append(norm)
            
            results[b_type]['means'].append(np.mean(grad_norms))
            results[b_type]['stds'].append(np.std(grad_norms))

    # Step 5: Visualization
    print("Plotting results...")
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    axs = axs.flatten()
    
    for i, b_type in enumerate(baselines):
        ax = axs[i]
        means = np.array(results[b_type]['means'])
        stds = np.array(results[b_type]['stds'])
        
        ax.plot(sample_sizes, means, label='Mean Gradient Norm', color='blue', marker='o')
        ax.fill_between(sample_sizes, means - stds, means + stds, color='blue', alpha=0.2, label='±1 Std Dev')
        
        ax.set_title(f"Baseline: {b_type}")
        ax.set_xlabel("Sample Size (Trajectories)")
        ax.set_ylabel("Gradient Estimate Magnitude")
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig("plots/gradient_estimate_variance.png")
    print("Analysis complete. Plot saved to plots/gradient_estimate_variance.png")