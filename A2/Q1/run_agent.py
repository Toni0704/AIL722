
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import imageio
import numpy as np
import math
import os
import random
import matplotlib.pyplot as plt
import pandas as pd 
from dataclasses import dataclass
from collections import defaultdict
from frozenlake import DiagonalFrozenLake
from cliff import MultiGoalCliffWalkingEnv
import json
from agent import q_learning_for_cliff, SARSA, expected_SARSA, monte_carlo, q_learning_for_frozenlake


def plot_rewards(rewards_data, plot_path, title='Average Episodic Rewards Over Training'):
    """Plots the average learning curves for multiple algorithms."""
    plt.figure(figsize=(12, 8))
    for label, rewards in rewards_data.items():
        plt.plot(rewards, label=label)
    plt.title(title)
    plt.xlabel('Episodes')
    plt.ylabel('Average Reward')
    plt.legend()
    plt.grid(True)
    plt.savefig(plot_path)
    plt.close()

def plot_goal_visits(visits_data, plot_path):
    """Creates a grouped bar chart for safe vs. risky goal visits."""
    labels = list(visits_data.keys())
    safe_visits = [v['safe'] for v in visits_data.values()]
    risky_visits = [v['risky'] for v in visits_data.values()]
    
    x = np.arange(len(labels))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 7))
    rects1 = ax.bar(x - width/2, safe_visits, width, label='Safe Goal')
    rects2 = ax.bar(x + width/2, risky_visits, width, label='Risky Goal')
    
    ax.set_ylabel('Average Number of Visits')
    ax.set_title('Average Goal Visits During Training')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    
    ax.bar_label(rects1, padding=3)
    ax.bar_label(rects2, padding=3)
    
    fig.tight_layout()
    plt.savefig(plot_path)
    plt.close()


def evaluate_policy(env, q_table, num_episodes=100):
    """Evaluates a given policy for a number of episodes."""
    rewards = []
    for i in range(num_episodes):
        state, _ = env.reset(seed=i) # Use a different seed for each evaluation episode
        terminated = False
        truncated = False
        total_episode_reward = 0
        while not terminated and not truncated:
            action = np.argmax(q_table[state, :]) # Greedy action
            state, reward, terminated, truncated, _ = env.step(action)
            total_episode_reward += reward
        rewards.append(total_episode_reward)
    return rewards

def generate_gif(env, q_table, filename):
    """Generates a GIF of an agent's trajectory for the Cliff environment."""
    frames = []
    state, _ = env.reset(seed=random.randint(0, 1000))
    terminated = False
    
    env_render = MultiGoalCliffWalkingEnv(render_mode='rgb_array')
    env_render.agent_pos = env.agent_pos
    env_render.checkA = env.checkA
    env_render.checkB = env.checkB
    
    for _ in range(200): # Max steps to prevent infinite loops in GIF
        frames.append(env_render.render())
        action = np.argmax(q_table[state, :])
        state, _, terminated, _, _ = env.step(action)
        
        env_render.agent_pos = env.agent_pos
        env_render.checkA = env.checkA
        env_render.checkB = env.checkB
        if terminated:
            break

    frames.append(env_render.render()) # Add final frame
    env_render.close()
    imageio.mimsave(filename, frames, fps=5)
    
def generate_frozenlake_gif(env, q_table, filename):
    """Generates a GIF of an agent's trajectory for the FrozenLake environment."""
    frames = []
    start_state = env.start_state
    
    # Create a new env instance for rendering
    env_render = DiagonalFrozenLake(render_mode='rgb_array', start_state=start_state)
    env_render.reset(seed=random.randint(0, 1000))

    state = env_render.state_to_index(env_render.agent_pos)
    
    for _ in range(100): # Max steps for GIF
        frames.append(env_render.render())
        action = np.argmax(q_table[state, :])
        state, _, terminated, _, _ = env_render.step(action)
        if terminated:
            break
            
    frames.append(env_render.render()) # Final frame
    env_render.close()
    imageio.mimsave(filename, frames, fps=3)


def run_cliff_walking():
    """Runs the training, evaluation, and visualization for the Cliff Walking environment."""
    print("=============================================")
    print("=== Running Experiments for Cliff Walking ===")
    print("=============================================")
    env = MultiGoalCliffWalkingEnv()
    
    # Create directories for outputs
    os.makedirs('plots', exist_ok=True)
    os.makedirs('gifs', exist_ok=True)

    algorithms = {
        'qlearning': q_learning_for_cliff,
        'sarsa': SARSA,
        'expected_sarsa': expected_SARSA
    }

    training_rewards = {}
    goal_visits = {}
    evaluation_results = {}
    
    for name, func in algorithms.items():
        print(f"--- Training {name.upper()} ---")
        best_q_table, avg_rewards, safe_visits, risky_visits = func(env)
        
        training_rewards[name] = avg_rewards
        goal_visits[name] = {'safe': safe_visits, 'risky': risky_visits}
        
        plot_rewards({name: avg_rewards}, f'plots/{name}_plot.png', title=f'Episodic Rewards for {name.upper()}')

        print(f"--- Evaluating {name.upper()} ---")
        eval_rewards = evaluate_policy(env, best_q_table)
        mean_reward = np.mean(eval_rewards)
        std_reward = np.std(eval_rewards)
        # Map algorithm names to desired JSON format
        json_name_mapping = {
            'qlearning': 'QLearning',
            'sarsa': 'Sarsa',
            'expected_sarsa': 'ExpectedSarsa'
        }
        
        evaluation_results[json_name_mapping[name]] = {'mean': mean_reward, 'std': std_reward}
        
        print(f"--- Generating GIF for {name.upper()} ---")
        generate_gif(env, best_q_table, f'gifs/{name}.gif')

    print("--- Generating comparison plots ---")
    plot_goal_visits(goal_visits, 'plots/average_goal_visits.png')
    
    with open('evaluation/cliff_evaluation_results.json', 'w') as f:
        json.dump(evaluation_results, f, indent=4)
        
    print("\n--- Cliff Walking tasks complete! ---")
    env.close()

def run_frozenlake():
    """Runs the training, evaluation, and visualization for the Frozen Lake environment."""
    print("\n==========================================")
    print("=== Running Experiments for Frozen Lake ===")
    print("==========================================")
    
    start_positions = [(0, 3), (0, 5)]
    algorithms = {'mc': monte_carlo, 'qlearning': q_learning_for_frozenlake}
    all_evaluation_results = {}
    
    for start_pos in start_positions:
        print(f"\n--- Running for Start Position: {start_pos} ---")
        env = DiagonalFrozenLake(start_state=start_pos)
        start_pos_str = f"({start_pos[0]},{start_pos[1]})"
        
        for name, func in algorithms.items():
            print(f"--- Training {name.upper()} for start {start_pos} ---")
            q_table, rewards, _, _ = func(env)
            
            # Plotting
            plot_name = f'frozenlake_{name}_{start_pos_str}.png'
            plot_rewards({name: rewards}, f'plots/{plot_name}', title=f'Episodic Rewards for {name.upper()} (Start: {start_pos})')
            
            # Evaluation
            print(f"--- Evaluating {name.upper()} for start {start_pos} ---")
            eval_rewards = evaluate_policy(env, q_table)
            mean_reward = np.mean(eval_rewards)
            std_reward = np.std(eval_rewards)
            # Map algorithm names to desired JSON format for frozen lake
            json_name_mapping = {
                'mc': f'MonteCarloOnPolicy{start_pos_str}',
                'qlearning': f'QLearning{start_pos_str}'
            }

            all_evaluation_results[json_name_mapping[name]] = {'mean': mean_reward, 'std': std_reward}

            # GIF Generation
            print(f"--- Generating GIF for {name.upper()} for start {start_pos} ---")
            gif_name = f'frozenlake_{name}_{start_pos_str}.gif'
            generate_frozenlake_gif(env, q_table, f'gifs/{gif_name}')

        env.close()

    with open('evaluation/frozenlake_variant_evaluation_results.json', 'w') as f:
        json.dump(all_evaluation_results, f, indent=4)
    
    print("\n--- Frozen Lake tasks complete! ---")


if __name__ == '__main__':
    # run_cliff_walking()
    run_frozenlake()
    print("\n--- All tasks complete! ---")
    print("Outputs saved in 'plots/', 'gifs/', 'evaluation/diff_evaluation_results.json', and 'evaluation/frozenlake_variant_evaluation_results.json'")
