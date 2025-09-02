import numpy as np
import time
from env import FootballSkillsEnv

def value_iteration_time_dependent(env, max_horizon=40, gamma=0.95):
    num_states = env.grid_size**2 * 2
    num_actions = env.action_space.n
    V = np.zeros((max_horizon + 1, num_states))
    optimal_policy = np.zeros((max_horizon, num_states), dtype=int)
    transition_calls = 0
    
    for t in range(max_horizon - 1, -1, -1):
        for s in range(num_states):
            state = env.index_to_state(s)

            # ensure
            if env._is_terminal(state):
                V[t][s] = 0
                optimal_policy[t][s] = -1
                continue
            
            
            q_values = np.zeros(num_actions)
            for a in range(num_actions):
                if state[2] == 1 and a in env.shooting_actions:
                    continue
                
                transitions = env.get_transitions_at_time(state, a, time_step=t)
                transition_calls += 1
                
                for prob, next_state in transitions:
                    reward = env._get_reward(next_state[0:2], a, state[0:2]) # p(s',a,s)
                    next_s = env.state_to_index(next_state)
                    q_values[a] += prob * (reward + gamma * V[t + 1, next_s])
                    
            V[t, s] = np.max(q_values)
            optimal_policy[t, s] = np.argmax(q_values)
    
    return optimal_policy, V, transition_calls

def value_iteration_stationary(env, gamma = 0.95, theta = 1e-6):
    num_states = env.grid_size**2 * 2
    num_actions = env.action_space.n
    V = np.zeros(num_states)
    
    num_iterations = 0
    transition_calls = 0
    
    while True:
        delta = 0
        V_old = V.copy()
        
        for s in range(num_states):
            state = env.index_to_state(s)
            
            if env._is_terminal(state):
                V[s] = 0
                continue
            
            q_values = np.zeros(num_actions)
            for a in range(num_actions):
                if state[2] == 1 and a in env.shooting_actions:
                    continue
                
                transitions = env.get_transitions_at_time(state,a)
                transition_calls += 1
                
                for prob, next_state in transitions:
                    reward = env._get_reward(next_state[0:2], a, state[0:2])
                    next_s = env.state_to_index(next_state)
                    q_values[a] += prob * (reward + gamma * V_old[next_s])
                    
            V[s] = np.max(q_values)
            delta = max(delta, abs(V[s] - V_old[s]))
        
        num_iterations += 1
        if delta < theta:
            break
    
    # Find optimal policy
    optimal_policy = np.zeros(num_states, dtype=int)
    for s in range(num_states):
        state = env.index_to_state(s)
        
        if env._is_terminal(state):
            optimal_policy[s] = 0
            continue
        
        q_values = np.zeros(num_actions)
        for a in range(num_actions):
            if state[2] == 1 and a in env.shooting_actions:
                continue
            
            transitions = env.get_transitions_at_time(state,a)
            transition_calls += 1
            
            for prob, next_state in transitions:
                reward = env._get_reward(next_state[0:2], a, state[0:2])
                next_s = env.state_to_index(next_state)
                q_values[a] += prob * (reward + gamma * V[next_s])

        optimal_policy[s] = np.argmax(q_values)

    return optimal_policy, V, num_iterations, transition_calls



def evaluate_policy(env, policy, num_episodes=20, is_time_dependent=False):
    """
    Evaluates the given policy over a number of episodes.

    Args:
        env (FootballSkillsEnv): The environment instance.
        policy (numpy.ndarray): The policy to evaluate.
        num_episodes (int, optional): The number of episodes to run. Defaults to 20.
        is_time_dependent (bool, optional): Whether the policy is time-dependent. Defaults to False.

    Returns:
        tuple: (mean_reward, std_dev_reward)
            - mean_reward (float): The average total reward per episode.
            - std_dev_reward (float): The standard deviation of the total reward.
    """
    all_rewards = []
    for i in range(num_episodes):
        obs, _ = env.reset(seed=i)
        done = False
        truncated = False
        total_reward = 0
        t = 0
        while not done and not truncated:
            s = env.state_to_index(obs)
            if is_time_dependent:
                action = policy[t, s]
            else:
                action = policy[s]
            obs, reward, done, truncated, _ = env.step(action)
            total_reward += reward
            t += 1
        all_rewards.append(total_reward)
    
    return np.mean(all_rewards), np.std(all_rewards)

def save_policy_gif(policy, filename, envr=FootballSkillsEnv, horizon=40):
    """
    A helper function to generate a GIF for a given policy, handling
    both stationary and time-dependent policies by converting them
    to a 2D format for the env's get_gif function.
    """
    env = envr(render_mode="gif", degrade_pitch=True)
    if isinstance(policy, np.ndarray) and policy.ndim == 1:
        # If the policy is 1D (stationary), tile it to be 2D
        policy = np.tile(policy, (horizon, 1))
    env.get_gif(policy, filename=filename)
    
    
if __name__ == '__main__':
    # Initialize the non-stationary environment
    env_degraded = FootballSkillsEnv(render_mode='gif', degrade_pitch=True)
    
    print("Beginning non-stationary environment analysis...")

    # Run Time-Dependent Value Iteration
    start_time_tdvi = time.time()
    tdvi_policy, _, tdvi_calls = value_iteration_time_dependent(env_degraded)
    end_time_tdvi = time.time()
    tdvi_time = end_time_tdvi - start_time_tdvi
    
    print("\n--- Time-Dependent Value Iteration Results ---")
    # print(f"Total time taken: {tdvi_time:.2f} seconds")
    print(f"Total calls to get_transitions_at_time: {tdvi_calls}")
    print("Optimal time-dependent policy obtained.")

    # Evaluate Time-Dependent Value Iteration policy
    tdvi_mean_reward, tdvi_std_reward = evaluate_policy(env_degraded, tdvi_policy, is_time_dependent=True)
    print(f"Mean reward over 20 episodes: {tdvi_mean_reward:.2f}")
    print(f"Standard deviation of reward: {tdvi_std_reward:.2f}")

    # Generate GIF for Time-Dependent Value Iteration
    print("Generating GIF for Time-Dependent Value Iteration...")
    save_policy_gif(tdvi_policy, filename="time_dependent_vi.gif")



    # Run Standard Value Iteration on the non-stationary env
    start_time_svi = time.time()
    svi_policy, _, svi_iters, svi_calls = value_iteration_stationary(env_degraded)
    end_time_svi = time.time()
    svi_time = end_time_svi - start_time_svi
    
    print("\n--- Stationary Value Iteration Results ---")
    print(f"Number of iterations: {svi_iters}")
    # print(f"Total time taken: {svi_time:.2f} seconds")
    print(f"Total calls to get_transitions_at_time: {svi_calls}")
    print("Optimal stationary policy obtained.")
    
    # Evaluate Stationary Value Iteration policy
    svi_mean_reward, svi_std_reward = evaluate_policy(env_degraded, svi_policy)
    print(f"Mean reward over 20 episodes: {svi_mean_reward:.2f}")
    print(f"Standard deviation of reward: {svi_std_reward:.2f}")

    # Generate GIF for Stationary Value Iteration
    print("Generating GIF for Stationary Value Iteration...")
    save_policy_gif(svi_policy, filename="degraded_stationary_vi.gif")
    
    print("\n--- Summary of Analysis ---")
    print("Time-Dependent Value Iteration:")
    print(f"  Mean Reward: {tdvi_mean_reward:.2f}, Std Dev: {tdvi_std_reward:.2f}")
    print(f"  Transition Calls: {tdvi_calls}")
    print("\nStationary Value Iteration:")
    print(f"  Mean Reward: {svi_mean_reward:.2f}, Std Dev: {svi_std_reward:.2f}")
    print(f"  Transition Calls: {svi_calls}")
