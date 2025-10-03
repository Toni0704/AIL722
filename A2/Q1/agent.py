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

def select_action(q_table, state, epsilon, env):
    """
    Selects an action using an epsilon-greedy policy.
    """
    if random.uniform(0, 1) < epsilon:
        return env.action_space.sample()  # Explore
    else:
        return np.argmax(q_table[state, :]) # Exploit
    


def SARSA(env):
    '''
    Implement the SARSA algorithm to find the optimal policy for the given environment.
    return: best Q table -> np.array of shape (num_states, num_actions)
    return average training_rewards across 10 seeds-> []
    return: average safe_visits across 10 seeds -> float
    return: average risky_visits across 10 seeds -> float
    '''
    # Hyperparameters
    num_seeds = 10
    num_episodes = int(1e5)
    max_steps_per_episode = 1000
    alpha = 0.1
    gamma = 0.99

    # Epsilon-greedy parameters
    min_epsilon = 0.01
    max_epsilon = 1.0
    epsilon_decay_rate = (max_epsilon - min_epsilon) / num_episodes  # Linear decay to reach min_epsilon by the end
    
    all_seeds_rewards = []
    all_seeds_safe_visits = []
    all_seeds_risky_visits = []
    q_tables_per_seed = []
    
    for seed in range(num_seeds):
        env.reset(seed=seed)
        random.seed(seed)
        np.random.seed(seed)
        epsilon = 1.0
        
        q_table = np.zeros((env.observation_space.n, env.action_space.n))
        
        rewards_current_seed = []
        safe_visits_current_seed = 0
        risky_visits_current_seed = 0
        
        for episode in range(num_episodes):
            state, _ = env.reset(seed=seed)
            total_episode_reward = 0
            terminated = False
            
            action = select_action(q_table, state, epsilon, env)
            
            for step in range(max_steps_per_episode):
                next_state, reward, terminated, _, info = env.step(action)
                next_action = select_action(q_table, next_state, epsilon, env)
                
                # Update Q-value using SARSA update rule
                td_target = reward + gamma * q_table[next_state, next_action]
                td_error = td_target - q_table[state, action]
                q_table[state, action] += alpha * td_error
                
                state = next_state
                action = next_action
                total_episode_reward += reward
                
                if terminated:
                    if info.get("goal") == "safe":
                        safe_visits_current_seed += 1
                    elif info.get("goal") == "risky":
                        risky_visits_current_seed += 1
                    break
                
            rewards_current_seed.append(total_episode_reward)
            
            # Decay epsilon
            epsilon = epsilon - epsilon_decay_rate
                
        all_seeds_rewards.append(rewards_current_seed)
        all_seeds_safe_visits.append(safe_visits_current_seed)
        all_seeds_risky_visits.append(risky_visits_current_seed)
        q_tables_per_seed.append(q_table)
        
    # Averaging results across seeds
    episode_rewards = np.mean(all_seeds_rewards, axis=0)
    safe_visits = np.mean(all_seeds_safe_visits)
    risky_visits = np.mean(all_seeds_risky_visits)
    
    # Find the best Q-table (based on the highest total reward in the last 100 episodes)
    last_100_rewards = [np.sum(rewards[-100:]) for rewards in all_seeds_rewards]
    best_seed_index = np.argmax(last_100_rewards)
    Q = q_tables_per_seed[best_seed_index]

    return Q, episode_rewards, safe_visits, risky_visits

def q_learning_for_cliff(env):
    '''
    Implement the Q-learning algorithm to find the optimal policy for the given environment.
    return: best Q table -> np.array of shape (num_states, num_actions)
    return average training_rewards across 10 seeds-> []
    return: average safe_visits across 10 seeds -> float
    return: average risky_visits across 10 seeds -> float
    '''
    # Hyperparameters
    num_seeds = 10
    num_episodes = int(1e5)
    max_steps_per_episode = 1000
    alpha = 0.1
    gamma = 0.99

    # Epsilon-greedy parameters
    min_epsilon = 0.01
    max_epsilon = 1.0
    epsilon_decay_rate = (max_epsilon - min_epsilon) / num_episodes  # Linear decay to reach min_epsilon by the end
    
    all_seeds_rewards = []
    all_seeds_safe_visits = []
    all_seeds_risky_visits = []
    q_tables_per_seed = []
    
    for seed in range(num_seeds):
        env.reset(seed=seed)
        random.seed(seed)
        np.random.seed(seed)
        epsilon = 1.0
        
        q_table = np.zeros((env.observation_space.n, env.action_space.n))
        
        rewards_current_seed = []
        safe_visits_current_seed = 0
        risky_visits_current_seed = 0
        
        for episode in range(num_episodes):
            state, _ = env.reset(seed=seed)
            total_episode_reward = 0
            terminated = False
            
            for step in range(max_steps_per_episode):
                action = select_action(q_table, state, epsilon, env) #################################
                next_state, reward, terminated, _, info = env.step(action)
                
                # Update Q-value using Q-learning update rule
                best_next_q_value = np.max(q_table[next_state, :])
                td_target = reward + gamma * best_next_q_value
                td_error = td_target - q_table[state, action]
                q_table[state, action] = q_table[state, action] + alpha * td_error

                state = next_state
                total_episode_reward += reward
                
                if terminated:
                    if info.get("goal") == "safe":
                        safe_visits_current_seed += 1
                    elif info.get("goal") == "risky":
                        risky_visits_current_seed += 1
                    break
                
            rewards_current_seed.append(total_episode_reward)
            
            # Decay epsilon
            epsilon = epsilon - epsilon_decay_rate
            
        all_seeds_rewards.append(rewards_current_seed)
        all_seeds_safe_visits.append(safe_visits_current_seed)
        all_seeds_risky_visits.append(risky_visits_current_seed)
        q_tables_per_seed.append(q_table)
    
    # Averaging results across seeds
    episode_rewards = np.mean(all_seeds_rewards, axis=0)
    safe_visits = np.mean(all_seeds_safe_visits)
    risky_visits = np.mean(all_seeds_risky_visits)
    
    # Find the best Q-table (based on the highest total reward in the last 100 episodes)
    last_100_rewards = [np.sum(rewards[-100:]) for rewards in all_seeds_rewards]
    best_seed_index = np.argmax(last_100_rewards)
    Q = q_tables_per_seed[best_seed_index]

    return Q, episode_rewards, safe_visits, risky_visits

def expected_SARSA(env):
    '''
    Implement the Expected SARSA algorithm to find the optimal policy for the given environment.
    return: best Q table -> np.array of shape (num_states, num_actions)
    return average training_rewards across 10 seeds-> []
    return: average safe_visits across 10 seeds -> float
    return: average risky_visits across 10 seeds -> float
    '''
    # Hyperparameters
    num_seeds = 10
    num_episodes = int(1e5)
    max_steps_per_episode = 1000
    alpha = 0.1
    gamma = 0.99

    # Epsilon-greedy parameters
    min_epsilon = 0.01
    max_epsilon = 1.0
    epsilon_decay_rate = (max_epsilon - min_epsilon) / num_episodes  # Linear decay to reach min_epsilon by the end
    
    all_seeds_rewards = []
    all_seeds_safe_visits = []
    all_seeds_risky_visits = []
    q_tables_per_seed = []
    
    for seed in range(num_seeds):
        env.reset(seed=seed)
        random.seed(seed)
        np.random.seed(seed)
        epsilon = 1.0
        
        q_table = np.zeros((env.observation_space.n, env.action_space.n))
        
        rewards_current_seed = []
        safe_visits_current_seed = 0
        risky_visits_current_seed = 0
        
        for episode in range(num_episodes):
            state, _ = env.reset(seed=seed)
            total_episode_reward = 0
            terminated = False
            
            for step in range(max_steps_per_episode):
                action = select_action(q_table, state, epsilon, env)
                next_state, reward, terminated, _, info = env.step(action)
                                
                # Update Q-value using Expected SARSA update rule
                q_next_state = q_table[next_state, :]
                best_action = np.argmax(q_next_state)
                num_actions = env.action_space.n
                
                expected_q_value = 0
                for a_idx in range(num_actions):
                    if a_idx == best_action:
                        action_prob = 1 - epsilon + (epsilon / num_actions)
                    else:
                        action_prob = epsilon / num_actions
                    
                    expected_q_value += action_prob * q_next_state[a_idx]
                
                td_target = reward + gamma * expected_q_value
                td_error = td_target - q_table[state, action]
                q_table[state, action] += alpha * td_error
                
                state = next_state
                total_episode_reward += reward
                
                if terminated:
                    if info.get("goal") == "safe":
                        safe_visits_current_seed += 1
                    elif info.get("goal") == "risky":
                        risky_visits_current_seed += 1
                    break
                
            rewards_current_seed.append(total_episode_reward)
            
            # Decay epsilon
            epsilon = epsilon - epsilon_decay_rate
            
        all_seeds_rewards.append(rewards_current_seed)
        all_seeds_safe_visits.append(safe_visits_current_seed)
        all_seeds_risky_visits.append(risky_visits_current_seed)
        q_tables_per_seed.append(q_table)
    
    # Averaging results across seeds
    episode_rewards = np.mean(all_seeds_rewards, axis=0)
    safe_visits = np.mean(all_seeds_safe_visits)
    risky_visits = np.mean(all_seeds_risky_visits)
    
    # Find the best Q-table (based on the highest total reward in the last 100 episodes)
    last_100_rewards = [np.sum(rewards[-100:]) for rewards in all_seeds_rewards]
    best_seed_index = np.argmax(last_100_rewards)
    Q = q_tables_per_seed[best_seed_index]

    return Q, episode_rewards, safe_visits, risky_visits


def monte_carlo(env):
    '''
    Implement the Monte Carlo algorithm to find the optimal policy for the given environment.
    Return Q table.
    return: Q table -> np.array of shape (num_states, num_actions)
    return: episode_rewards -> []
    return: _ 
    return: _ 
    '''
    #  Hyperparameters
    num_episodes = int(1e5)
    max_steps_per_episode = 100
    gamma = 0.99
    
    epsilon = 1.0
    max_epsilon = 1.0
    min_epsilon = 0.01
    epsilon_decay_rate = (max_epsilon - min_epsilon) / num_episodes  # Linear decay to reach min_epsilon by the end
    
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    returns_sum = defaultdict(float)
    returns_count = defaultdict(float)
    
    episode_rewards = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        current_episode = []
        terminated = False
        total_episode_reward = 0
        
        for _ in range(max_steps_per_episode):
            action = select_action(Q, state, epsilon, env)
            next_state, reward, terminated, _, info = env.step(action)
            current_episode.append((state, action, reward))
            total_episode_reward += reward
            if terminated:
                break
            state = next_state
        
        episode_rewards.append(total_episode_reward)
        
        epsilon = epsilon - epsilon_decay_rate
        
        G = 0
        visited_state_actions = set()
        for state, action, reward in reversed(current_episode):
            G = reward + gamma * G
            if (state, action) not in visited_state_actions:
                returns_sum[(state,action)] += G
                returns_count[(state,action)] += 1
                Q[state, action] = returns_sum[(state,action)] / returns_count[(state,action)]
                visited_state_actions.add((state, action))
    

    return Q, episode_rewards, _, _

def q_learning_for_frozenlake(env):
    '''
    Implement the Q-learning algorithm to find the optimal policy for the given environment.
    return: Q table -> np.array of shape (num_states, num_actions)
    return episode_rewards_for_one_seed -> []
    '''
    #  Hyperparameters
    num_episodes = int(1e5)
    max_steps_per_episode = 100
    alpha = 0.1
    gamma = 0.99
    
    epsilon = 1.0
    max_epsilon = 1.0
    min_epsilon = 0.01
    epsilon_decay_rate = (max_epsilon - min_epsilon) / num_episodes  # Linear decay to reach min_epsilon by the end
    
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    episode_rewards = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        total_episode_reward = 0
        terminated = False
        
        for _ in range (max_steps_per_episode):
            action = select_action(Q, state, epsilon, env)
            next_state, reward, terminated, _, info = env.step(action)
            
            # Q-Learning Update Rule
            best_next_q_value = np.max(Q[next_state, :])
            td_target = reward + gamma * best_next_q_value
            td_error = td_target - Q[state, action]
            Q[state, action] += alpha * td_error
            
            state = next_state
            total_episode_reward += reward
            
            if terminated:
                break
        
        episode_rewards.append(total_episode_reward)
        epsilon = epsilon - epsilon_decay_rate

    return Q, episode_rewards, _, _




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
        evaluation_results[name] = {'mean': mean_reward, 'std': std_reward}
        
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
            all_evaluation_results[f'{name}_start_{start_pos_str}'] = {'mean': mean_reward, 'std': std_reward}

            # GIF Generation
            print(f"--- Generating GIF for {name.upper()} for start {start_pos} ---")
            gif_name = f'frozenlake_{name}_{start_pos_str}.gif'
            generate_frozenlake_gif(env, q_table, f'gifs/{gif_name}')

        env.close()

    with open('evaluation/frozenlake_variant_evaluation_results.json', 'w') as f:
        json.dump(all_evaluation_results, f, indent=4)
    
    print("\n--- Frozen Lake tasks complete! ---")


if __name__ == '__main__':
    run_cliff_walking()
    run_frozenlake()
    print("\n--- All tasks complete! ---")
    print("Outputs saved in 'plots/', 'gifs/', 'evaluation/diff_evaluation_results.json', and 'evaluation/frozenlake_variant_evaluation_results.json'")
