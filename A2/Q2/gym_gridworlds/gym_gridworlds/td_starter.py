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


behavior_Q = create_behaviour()

def tdis(env, num_episodes, seed, gamma, alpha, noise=0):
    """
    Implement Temporal Difference learning with Importance Sampling (TDIS).
    
    This is an off-policy TD control method that uses importance sampling
    to correct for the difference between behavior and target policies.
    
    Args:
        env: The environment
        num_episodes: Number of episodes to train
        seed: Random seed for episode generation
        gamma: Discount factor
        alpha: Learning rate
        
    Returns:
        Q: Action-value function (dict of state -> array of action values)
        final_policy: Final deterministic policy (array)
    """
    set_global_seed(seed)
    n_actions = env.action_space.n
    n_states = env.observation_space.n
    
    epsilon_start = 0.5
    epsilon_end = 0.001
    epsilon_decay = 0.9999
    epsilon = epsilon_start
    
    # TODO: Initialize Q-values 
    # Hint: Use defaultdict with lambda to create zero arrays for new states
    Q = defaultdict(lambda: np.ones(n_actions) * 1.0)

    behavior_Q = create_behaviour(noise=noise)

    def target_policy(state):
        """
        TODO: Implement the target policy
        
        Args:
            state: Current state
            
        Returns:
            action: Action to take (integer)
        """
        pass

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

    def get_target_prob(state, action, current_epsilon):
        """Probability of action under an epsilon-greedy target policy."""
        best_action = np.argmax(Q[state])
        if action == best_action:
            return 1.0 - current_epsilon + current_epsilon / n_actions
        else:
            return current_epsilon / n_actions
        
    episode_rewards = []
    
    # Training loop
    for episode in range(num_episodes):
        state, _ = env.reset(seed=seed + episode)
        done = False
        episode_reward = 0
        
        current_alpha = alpha
        
        
        while not done:
            action = behavior_policy(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            
            behaviour_prob = max(get_behavior_prob(state, action), 1e-10)
            target_prob = get_target_prob(state, action, epsilon)
            rho = np.clip(target_prob / behaviour_prob, 0, 10)
            
            if not done:
                next_q_values = Q[next_state]
                expected_q = 0
                for a_next in range(n_actions):
                    expected_q += get_target_prob(next_state, a_next, epsilon) * next_q_values[a_next]
                td_target = reward + gamma * expected_q
            else:
                td_target = reward
            
            td_error = td_target - Q[state][action]
            Q[state][action] += current_alpha * rho * td_error
            
            state = next_state
        
        episode_rewards.append(episode_reward)
        epsilon = max(epsilon * epsilon_decay, epsilon_end)
        # epsilon = epsilon_start - (epsilon_start - epsilon_end) * (episode / num_episodes)
    
    final_policy = np.zeros(n_states, dtype=int)
    for s in range(n_states):
        final_policy[s] = np.argmax(Q[s])
            
    return Q, final_policy, episode_rewards

def evaluate_policy(env, policy, n_episodes=100, max_steps=500):
    """
    Evaluate a given policy by running it for multiple episodes.
    
    Args:
        env: The environment
        policy: Policy to evaluate (array of actions for each state)
        n_episodes: Number of episodes to evaluate
        max_steps: Maximum steps per episode
        
    Returns:
        tuple: (mean_reward, min_reward, max_reward, std_reward, success_rate)
    """
    rewards = []
    success_rate = 0

    for episode in range(n_episodes):
        state, _ = env.reset(seed=episode)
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
        
        # Consider episode successful if reward > 0.5
        if episode_reward > 0.5:
            success_rate += 1

    return (np.mean(rewards), np.min(rewards), np.max(rewards), 
            np.std(rewards), success_rate / n_episodes)


def generate_policy_gif(env, policy, filename='policy_run_tdis.gif', max_steps=100, seed=42):
    """Generate a GIF showing the policy in action."""
    frames = []
    print(f"\nGenerating GIF... saving to {filename}")
    
    # Use the same noise setting as the environment for accurate rendering
    env_render = gymnasium.make(env.spec.id, render_mode='rgb_array', random_action_prob=0.1)
    state, _ = env_render.reset(seed=seed)
    done = False
    steps = 0
    
    # Run episode and capture frames
    while not done and steps < max_steps:
        frames.append(env_render.render())
        action = policy[state]
        state, _, terminated, truncated, _ = env_render.step(action)
        done = terminated or truncated
        steps += 1
    
    # Add 2 extra frames after termination
    if frames:
        for _ in range(2):
            frames.append(env_render.render())
    
    env_render.close()
    
    # Save the GIF
    folder = os.path.dirname(filename)
    if folder and not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)
        
    if frames:
        imageio.mimsave(filename, frames, fps=3)
        print(f"GIF saved successfully to {os.path.abspath(filename)}")
    else:
        print("Warning: No frames were generated for the GIF.")


if __name__ == '__main__':
    
    # Start overall timer
    total_start_time = time.time()
    
    # --- Experiment Hyperparameters ---
    num_seeds = 10
    num_episodes = 50000
    gamma = 0.99
    # alpha = 0.25
    alpha = 0.05
    noise_levels = [0.0, 0.01, 0.1]
    
    # --- Directory Setup ---
    output_dir = "."
    plot_dir = os.path.join(output_dir, "plots")
    gif_dir = os.path.join(output_dir, "gifs")
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs(gif_dir, exist_ok=True)
    
    all_results = {}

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
            
            q_values, policy, episode_rewards = tdis(env, num_episodes, seed, gamma, alpha, noise)
            all_seed_rewards.append(episode_rewards)
            
            mean_reward, _, _, std_reward, success_rate = evaluate_policy(env, policy)
            seed_time = time.time() - seed_start_time
            print(f"  Evaluation complete: Mean Reward={mean_reward:.3f} ± {std_reward:.3f}, Success Rate={success_rate:.2f}")
            print(f"  Seed {seed + 1} completed in {seed_time:.2f} seconds")
            
            if mean_reward > best_avg_reward:
                best_avg_reward = mean_reward
                best_policy = policy
        
        print(f"\n--- Post-Training Analysis for Noise={noise} ---")
        
        # Plot learning curve across all seeds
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
        plt.title(f'TD Importance Sampling Learning Curve (Noise={noise})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plot_path = os.path.join(plot_dir, f"temporal_difference_reward_curve_({noise}).png")
        plt.savefig(plot_path)
        plt.close()
        print(f"Learning curve plot saved to: {plot_path}")
        

        # Final evaluation of the best policy found
        final_mean, _, _, final_std, final_success = evaluate_policy(env, best_policy, n_episodes=100)
        
        all_results[f"TD0_ImportanceSampling({noise})"] = {
            "mean": float(final_mean),
            "std": float(final_std)
        }
        
        # Generate GIF of the best policy
        if best_policy is not None:
            gif_path = os.path.join(gif_dir, f"temporal_difference_gif_({noise}).gif")
            generate_policy_gif(env, best_policy, filename=gif_path)
        else:
            print("No valid policy was found to generate a GIF.")

        print(f"Best policy is: {best_policy}")
        
        noise_time = time.time() - noise_start_time
        print(f"Noise level {noise} completed in {noise_time:.2f} seconds ({noise_time/60:.2f} minutes)")
        
    # Save final results to a JSON file as per assignment spec
    results_path = os.path.join(output_dir, "evaluation/importance_sampling_evaluation_results.json")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    
    # Load existing results if file exists
    existing_results = {}
    if os.path.exists(results_path):
        with open(results_path, 'r') as f:
            existing_results = json.load(f)
    
    # Merge new results with existing ones
    existing_results.update(all_results)
    
    with open(results_path, 'w') as f:
        json.dump(existing_results, f, indent=4)

    total_time = time.time() - total_start_time
    print(f"\n{'='*60}\nAll experiments completed!\n{'='*60}")
    print(f"Total execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print(f"Final evaluation results saved to: {results_path}")

# if __name__ == '__main__':
#     # Training parameters
#     num_seeds = 10
#     num_episodes = 2000
#     gamma = 0.99
#     alpha = 0.25
#     noise_levels = [0.0, 0.01, 0.1]
    
#     env = gymnasium.make('Gym-Gridworlds/Full-4x5-v0', random_action_prob=0.1)
    
#     best_policy = None
#     best_q_values = None
    
#     print(f"--- Starting training across {num_seeds} seeds ---")

#     for seed in range(num_seeds):
#         print(f"\n--- Training Seed {seed + 1}/{num_seeds} ---")
#         set_global_seed(seed)
        
#         # Train the policy
#         q_values, policy, epsisode_rewards = tdis(env, num_episodes, seed, gamma, alpha)
        
#         # Evaluate the trained policy
#         mean_reward, min_reward, max_reward, std_reward, success_rate = evaluate_policy(env, policy)
        
#         print(f"\nResults: Mean={mean_reward:.3f}, Min={min_reward:.3f}, "
#               f"Max={max_reward:.3f}, Std={std_reward:.3f}, Success Rate={success_rate:.3f}")
       
#     action_map = {0: 'Up', 1: 'Down', 2: 'Left', 3: 'Right', 4: 'Stay'}
    
#     print("\nBest Optimal Policy (Action to take in each state):")
#     if best_policy is not None:
#         policy_grid = np.array([action_map[i] for i in best_policy]).reshape(GRID_ROWS, GRID_COLS)
#         print(policy_grid)
        
#         print("\nQ-values for State 0 (top-left) from the best policy:")
#         if 0 in best_q_values:
#             for action, value in enumerate(best_q_values[0]):
#                 print(f"  Action: {action_map[action]}, Q-value: {value:.3f}")
        
#         generate_policy_gif(env, best_policy, seed=1, filename='best_policy_run_tdis.gif')
#     else:
#         print("No successful policy was trained.")

#     env.close()
