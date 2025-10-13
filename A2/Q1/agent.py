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
    # Hyperparameters
    num_episodes = 50000
    max_steps_per_episode = 100
    gamma = 1
    alpha = 0.0001

    epsilon = 1
    max_epsilon = 1.0
    min_epsilon = 0.01
    # epsilon_decay_rate = (max_epsilon - min_epsilon) / num_episodes  # Linear decay

    Q = np.zeros((env.observation_space.n, env.action_space.n))
    episode_rewards = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        current_episode = []
        terminated = False
        total_episode_reward = 0

        # Generate episode
        for _ in range(max_steps_per_episode):
            action = select_action(Q, state, epsilon, env)
            next_state, reward, terminated, _, info = env.step(action)
            current_episode.append((state, action, reward))
            total_episode_reward += reward
            if terminated:
                break
            state = next_state

        episode_rewards.append(total_episode_reward)
        # epsilon = max(min_epsilon, epsilon - epsilon_decay_rate)
        # epsilon = max(min_epsilon, epsilon * 0.999995)
        epsilon = max(min_epsilon, 1/(episode+1))


        # Incremental MC Update (first-visit)
        G = 0
        visited_state_actions = set()
        for state, action, reward in reversed(current_episode):
            G = reward + gamma * G
            if (state, action) not in visited_state_actions:
                # Incremental update rule
                Q[state, action] = Q[state, action] + alpha * (G - Q[state, action])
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



def select_action(q_table, state, epsilon, env):
    """
    Selects an action using an epsilon-greedy policy.
    """
    if random.uniform(0, 1) < epsilon:
        return env.action_space.sample()  # Explore
    else:
        return np.argmax(q_table[state, :]) # Exploit