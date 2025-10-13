import gymnasium
import gym_gridworlds
import numpy as np
import random
import imageio
import os
import matplotlib.pyplot as plt 
from collections import defaultdict
from gymnasium.envs.registration import register
from behaviour_policies import create_behaviour
import json
import time

GRID_ROWS = 4
GRID_COLS = 5

# Register the custom environment
register(
    id="Gym-Gridworlds/Full-4x5-v0",
    entry_point="gym_gridworlds.gridworld:Gridworld",
    max_episode_steps=500,
    kwargs={"grid": "4x5_full"},
)

def set_global_seed(seed: int):
    """Set seed for reproducibility across modules."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def state_to_cord(state):
    """Convert state number to (row, col) coordinates."""
    return divmod(state, GRID_COLS)

def cord_to_state(row, col):
    """Convert (row, col) coordinates to state number."""
    return row * GRID_COLS + col


def monte_carlo_off_policy_control(env, num_episodes, seed, gamma, noise=0.0):
    """
    Implement Monte Carlo off-policy control using importance sampling.
    
    Args:
        env: The environment
        num_episodes: Number of episodes to train
        seed: Random seed for episode generation
        gamma: Discount factor
        
    Returns:
        Q: Action-value function (dict of state -> array of action values)
        final_policy: Final deterministic policy (array)
    """
    set_global_seed(seed)
    n_actions = env.action_space.n
    n_states = env.observation_space.n
    
    # TODO:
    # Hint: Use defaultdict for initialization
    Q = defaultdict(lambda: np.ones(n_actions) * 1.0)
    C = defaultdict(lambda: np.zeros(n_actions))


    def target_policy(state):
        """
        TODO: Implement the target policy 
        
        Args:
            state: Current state
            
        Returns:
            action: Action to take (integer)
        """
        return np.argmax(Q[state])
    
    behavior_Q = create_behaviour(noise=noise)

    def behavior_policy(state):
        """
        TODO: Implement the behavior policy
        
        Args:
            state: Current state
            
        Returns:
            action: Action to take (integer)
        """
        return np.random.choice(n_actions, p=behavior_Q[state])

    def get_behavior_prob(state, action):
        """TODO: Get the probability of taking action in state under behavior policy."""
        return behavior_Q[state][action]

    def get_target_prob(state, action):
        """
        TODO: Get the probability of taking action in state under target policy
        
        Args:
            state: Current state
            action: Action taken
            
        Returns:
            probability
        """
        pass

    episode_rewards = []
    # Main training loop
    for episode in range(num_episodes):
        trajectory = []
        state, _ = env.reset(seed=seed + episode)
        done = False
        ep_reward = 0
        
        while not done:
            action = behavior_policy(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            trajectory.append((state, action, reward))
            ep_reward += reward
            state = next_state
        
        episode_rewards.append(ep_reward)

        G = 0.0
        W = 1.0
        # max_weight = 10
        # alpha = 0.01

        # Process the episode in reverse order
        for t in range(len(trajectory) - 1, -1, -1):
            state, action, reward = trajectory[t]
            G = gamma * G + reward
            
            C[state][action] += W
            Q[state][action] += (W / C[state][action]) * (G - Q[state][action])

            if action != target_policy(state):
                break
            
            W = W * (1.0 / get_behavior_prob(state, action))
            # W = min(W, max_weight)

            if W == 0:
                break

   
    final_policy = np.zeros(n_states, dtype=int)
    for s in range(n_states):
        final_policy[s] = np.argmax(Q[s])
            
    return Q, final_policy, episode_rewards


def evaluate_policy(env, policy, n_episodes=100, max_steps=500):
    """
    Evaluate a given policy by running it for multiple episodes.
    """
    rewards = []
    success_count = 0
    for episode in range(n_episodes):
        state, _ = env.reset(seed=episode + num_episodes * 10)
        done = False
        episode_reward = 0
        steps = 0
        while not done and steps < max_steps:
            action = policy[state]
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            done = terminated or truncated
            steps += 1
        rewards.append(episode_reward)
        if episode_reward > 1.5:
            success_count += 1
    return (np.mean(rewards), np.min(rewards), np.max(rewards), 
            np.std(rewards), success_count / n_episodes)

def generate_policy_gif(env, policy, filename='policy_run_mc.gif', max_steps=100, seed=42):
    """Generate a GIF showing the policy in action."""
    frames = []
    print(f"\nGenerating GIF... saving to {filename}")

    env_render = gymnasium.make(env.spec.id, render_mode='rgb_array', random_action_prob=0.1)
    state, _ = env_render.reset(seed=seed)
    done = False
    steps = 0
    
    while not done and steps < max_steps:
        frames.append(env_render.render())
        action = policy[state]
        state, _, terminated, truncated, _ = env_render.step(action)
        done = terminated or truncated
        steps += 1
    
    # Add 2 more frames after termination
    if done:
        for _ in range(2):
            frames.append(env_render.render())
    
    if frames:
        for _ in range(5):
            frames.append(frames[-1])
    
    env_render.close()
    
    folder = os.path.dirname(filename)
    if folder and not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)
        
    if frames:
        imageio.mimsave(filename, frames, fps=3)
        print(f"GIF saved successfully to {os.path.abspath(filename)}")
    else:
        print("Warning: No frames were generated for the GIF.")


if __name__ == '__main__':
    
    # --- Experiment Hyperparameters ---
    num_seeds = 10
    num_episodes = 100000  
    gamma = 0.9
    noise_levels = [0.0, 0.01, 0.1]

    # --- Directory Setup ---
    output_dir = "."
    plot_dir = os.path.join(output_dir, "plots")
    gif_dir = os.path.join(output_dir, "gifs")
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs(gif_dir, exist_ok=True)

    all_results = {}
    
    # Start timing the entire experiment
    total_start_time = time.time()

    for noise in noise_levels:
        noise_start_time = time.time()
        print(f"\n{'='*60}\nRunning experiment with behavior policy noise = {noise}\n{'='*60}")
        env = gymnasium.make('Gym-Gridworlds/Full-4x5-v0', random_action_prob=0.1)
        
        best_policy = None
        best_avg_reward = -float('inf')
        all_seed_rewards = []
        
        for seed in range(num_seeds):
            seed_start_time = time.time()
            print(f"\n--- Training Seed {seed + 1}/{num_seeds} ---")
            
            q_values, policy, episode_rewards = monte_carlo_off_policy_control(env, num_episodes, seed, gamma, noise)
            all_seed_rewards.append(episode_rewards)
            
            mean_reward, _, _, std_reward, success_rate = evaluate_policy(env, policy)
            seed_time = time.time() - seed_start_time
            print(f"  Evaluation complete: Mean Reward={mean_reward:.3f} ± {std_reward:.3f}, Success Rate={success_rate:.2f}")
            print(f"  Seed {seed + 1} completed in {seed_time:.2f} seconds")
            
            if mean_reward > best_avg_reward:
                best_avg_reward = mean_reward
                best_policy = policy
        
        print(f"\n--- Post-Training Analysis for Noise={noise} ---")
        
        # Plot learning curve
        plt.figure(figsize=(12, 6))
        mean_rewards = np.mean(all_seed_rewards, axis=0)
        std_rewards = np.std(all_seed_rewards, axis=0)
        plt.plot(mean_rewards, label='Mean Reward')
        plt.fill_between(
            range(len(mean_rewards)), 
            mean_rewards - std_rewards, 
            mean_rewards + std_rewards, 
            alpha=0.1, 
            label='Std. Dev.'
        )
        plt.xlabel('Episode')
        plt.ylabel('Average Reward')
        plt.title(f'Monte Carlo Control Learning Curve (Noise={noise})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plot_path = os.path.join(plot_dir, f"monte_carlo_reward_curve_({noise}).png")
        plt.savefig(plot_path)
        plt.close()
        print(f"Learning curve plot saved to: {plot_path}")

        # Final evaluation of the best policy
        final_mean, _, _, final_std, final_success = evaluate_policy(env, best_policy, n_episodes=100)
        
        noise_time = time.time() - noise_start_time
        
        all_results[f"MC_ImportanceSampling({noise})"] = {
            "mean": float(final_mean),
            "std": float(final_std)
        }
        
        print(f"Noise level {noise} completed in {noise_time:.2f} seconds")
        
        # Generate GIF of the best policy
        if best_policy is not None:
            gif_path = os.path.join(gif_dir, f"monte_carlo_gif_({noise}).gif")
            generate_policy_gif(env, best_policy, filename=gif_path)
        else:
            print("No valid policy was found to generate a GIF.")

    total_time = time.time() - total_start_time

    # Save final results to a JSON file
    results_path = os.path.join(output_dir, "evaluation/importance_sampling_evaluation_results.json")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    
    # Load existing results if file exists
    existing_results = {}
    if os.path.exists(results_path):
        with open(results_path, 'r') as f:
            existing_results = json.load(f)
    
    # Merge new results with existing ones
    existing_results.update(all_results)
    
    # Save the combined results
    with open(results_path, 'w') as f:
        json.dump(existing_results, f, indent=4)

    print(f"\n{'='*60}\nAll experiments completed!\n{'='*60}")
    print(f"Total runtime: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print(f"Final evaluation results saved to: {results_path}")
