import numpy as np
import time
from collections import deque
from env import FootballSkillsEnv

def prioritized_value_iteration(env, gamma=0.95, theta=1e-6, max_iterations=10000):
    num_states = env.grid_size**2 * 2
    num_actions = env.action_space.n
    V = np.zeros(num_states)
    pq = deque()
    
    for s in range(num_states):
        pq.append(s)
    
    num_iterations = 0
    transition_calls = 0
    
    while pq and num_iterations < max_iterations:
        s = pq.popleft()
        state = env.index_to_state(s)
        
        if env._is_terminal(state):
            V[s] = 0
            continue
        
        Vs_old = V[s]
        
        q_values = np.zeros(num_actions)
        for a in range(num_actions):
            if state[2] == 1 and a in env.shooting_actions:
                continue
            
            transitions = env.get_transitions_at_time(state, a)
            transition_calls += 1
            
            for prob, next_state in transitions:
                reward = env._get_reward(next_state[:2], a, state[:2])
                next_s = env.state_to_index(next_state)
                q_values[a] += prob * (reward + gamma * V[next_s])
        
        V[s] = np.max(q_values)
        delta = abs(Vs_old - V[s])
        
        if delta > theta:
            pq.append(s)

        num_iterations += 1
        
    optimal_policy = np.zeros(num_states, dtype=int)
    for s in range(num_states):
        state = env.index_to_state(s)
        if env._is_terminal(state):
            optimal_policy[s] = -1
            continue
        
        q_values = np.zeros(num_actions)
        for a in range(num_actions):
            # if state[2] == 1 and a in env.shooting_actions:
            #     continue

            transitions = env.get_transitions_at_time(state, a)
            for prob, next_state in transitions:
                reward = env._get_reward(next_state[:2], a, state[:2])
                next_s = env.state_to_index(next_state)
                q_values[a] += prob * (reward + gamma * V[next_s])

        optimal_policy[s] = np.argmax(q_values)
    
    return optimal_policy, V, num_iterations, transition_calls


def evaluate_policy(env, policy, num_episodes=20):
    """
    Evaluates the given policy over a number of episodes.
    """
    all_rewards = []
    for i in range(num_episodes):
        obs, _ = env.reset(seed=i)
        done = False
        truncated = False
        total_reward = 0
        steps = 0
        while not done and not truncated:
            s_idx = env.state_to_index(obs)
            action = policy[s_idx]
            obs, reward, done, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
        all_rewards.append(total_reward)
    
    return np.mean(all_rewards), np.std(all_rewards)

if __name__ == '__main__':
    # Initialize the stationary environment
    env_stationary = FootballSkillsEnv(render_mode='gif', degrade_pitch=False)
    
    print("Beginning Prioritized Value Iteration analysis for stationary environment...")

    start_time = time.time()
    pvi_policy, _, pvi_iters, pvi_calls = prioritized_value_iteration(env_stationary)
    end_time = time.time()
    pvi_time = end_time - start_time
    
    print("\n--- Prioritized Value Iteration Results ---")
    print(f"Number of iterations: {pvi_iters}")
    print(f"Total time taken: {pvi_time:.2f} seconds")
    print(f"Total calls to get_transitions_at_time: {pvi_calls}")
    print("Optimal prioritized policy obtained.")
    
    # Evaluate Prioritized Value Iteration policy
    pvi_mean_reward, pvi_std_reward = evaluate_policy(env_stationary, pvi_policy)
    print(f"Mean reward over 20 episodes: {pvi_mean_reward:.2f}")
    print(f"Standard deviation of reward: {pvi_std_reward:.2f}")

    # Generate GIF for Prioritized Value Iteration
    print("Generating GIF for Prioritized Value Iteration...")
    env_stationary.get_gif(pvi_policy, filename="prioritized_vi.gif")
