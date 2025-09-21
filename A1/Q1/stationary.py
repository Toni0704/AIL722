from env import FootballSkillsEnv
import time
import numpy as np

def policy_iteration(env, gamma=0.95, theta=1e-6):
    '''
    Implements the Policy Iteration algorithm to find the optimal policy for the 
    Football Skills Environment.
    
    Args:
        envr (class, optional): Environment class to instantiate. Defaults to FootballSkillsEnv.
    
    Returns:
        tuple: (optimal_policy, value_function, num_iterations)
            - optimal_policy (dict): Maps state indices to optimal actions
            - value_function (numpy.ndarray): Value of each state under optimal policy  
            - num_iterations (int): Number of iterations until convergence
    
    Algorithm:
    1. Initialize arbitrary policy and value function
    2. Policy Evaluation: Iteratively update value function until convergence
    3. Policy Improvement: Update policy greedily based on current values  
    4. Repeat steps 2-3 until policy converges
    
    Key Environment Methods to Use:
    - env.state_to_index(state_tuple): Converts (x, y, has_shot) tuple to integer index
    - env.index_to_state(index): Converts integer index back to (x, y, has_shot) tuple
    - env.get_transitions_at_time(state, action, time_step=None): Default method for accessing transitions.
    - env._is_terminal(state): Check if state is terminal (has_shot=True)
    - env._get_reward(ball_pos, action, player_pos): Get reward for transition
    - env.reset(seed=None): Reset environment to initial state, returns (observation, info)
    - env.step(action): Execute action, returns (obs, reward, done, truncated, info)
    - env.get_gif(policy, seed=20, filename="output.gif"): Generate GIF visualization 
      of policy execution from given seed
    
    Key Env Variables Notes:
    - env.observation_space.n: Total number of states (use env.grid_size^2 * 2)
    - env.action_space.n: Total number of actions (7 actions: 4 movement + 3 shooting)
    - env.grid_size: Total number of rows in the grid
    '''
    
    num_states = env.grid_size**2 * 2  
    num_actions = env.action_space.n
    policy = np.random.randint(0, num_actions, size=num_states)
    V = np.zeros(num_states)

    num_iterations = 0
    transition_calls = 0
    
    while True:
        # Policy Evaluation
        while True:
            delta = 0
            V_old = V.copy()
            
            for s in range(num_states):
                state = env.index_to_state(s)
                
                # Terminal State
                if env._is_terminal(state):
                    V[s] = 0
                    continue
                
                action = policy[s]
                
                transitions = env.get_transitions_at_time(state,action)
                transition_calls += 1
                Vs_new = 0
                for prob, next_state in transitions:
                    reward = env._get_reward(next_state[0:2], action, state[0:2]) # r(s',a,s)
                    
                    next_s = env.state_to_index(next_state) # s'
                    Vs_new += prob*(reward + gamma * V_old[next_s]) # r(s',a,s) + γV(s')
                    
                V[s] = Vs_new
                delta = max(delta, abs(V[s] - V_old[s]))
                
            if delta < theta:
                break
                
        # Policy Improvement
        policy_stable = True
        for s in range(num_states):
            state = env.index_to_state(s)
            
            if env._is_terminal(state):
                V[s] = 0
                continue
            
            old_action = policy[s]
            
            q_values = np.zeros(num_actions)
            for a in range(num_actions):
                # if state[2] == 1 and a in env.shooting_actions:
                #     continue
                
                transitions = env.get_transitions_at_time(state,a)
                transition_calls += 1
                
                for prob, next_state in transitions:
                    reward = env._get_reward(next_state[0:2], a, state[0:2])
                    next_s = env.state_to_index(next_state)
                    q_values[a] += prob * (reward + gamma * V[next_s])
                    
            new_action = np.argmax(q_values)
            if new_action != old_action:
                policy_stable = False
            policy[s] = new_action

        num_iterations += 1
        if policy_stable:
            break

    return policy, V, num_iterations, transition_calls

def value_iteration(env, gamma=0.95, theta=1e-6):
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
                # if state[2] == 1 and a in env.shooting_actions:
                #     continue
                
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
    best_policy = np.zeros(num_states, dtype=int)
    for s in range(num_states):
        state = env.index_to_state(s)
        
        if env._is_terminal(state):
            best_policy[s] = 0
            continue
        
        q_values = np.zeros(num_actions)
        for a in range(num_actions):
            # if state[2] == 1 and a in env.shooting_actions:
            #     continue
            
            transitions = env.get_transitions_at_time(state,a)
            transition_calls += 1
            
            for prob, next_state in transitions:
                reward = env._get_reward(next_state[0:2], a, state[0:2])
                next_s = env.state_to_index(next_state)
                q_values[a] += prob * (reward + gamma * V[next_s])
                
        best_policy[s] = np.argmax(q_values)
    
    return best_policy, V, num_iterations, transition_calls


def evaluate_policy(env, policy, num_episodes=20):
    all_rewards = []
    print("Evaluating policy for 20 episodes...")
    for i in range(num_episodes):
        obs, _ = env.reset(seed=i)
        done = False
        truncated = False
        total_reward = 0
        while not done and not truncated:
            s = env.state_to_index(obs)
            action = policy[s]
            obs, reward, done, truncated, _ = env.step(action)
            total_reward += reward
        all_rewards.append(total_reward)
        # print(f"Episode {i + 1}: Total Reward = {total_reward}")

    return np.mean(all_rewards), np.std(all_rewards)


if __name__ == '__main__':
    # Initialize the stationary environment as requested
    env_normal = FootballSkillsEnv(render_mode='gif')
    print("Beginning stationary environment analysis...")

    # Run Policy Iteration
    start_time_pi = time.time()
    pi_policy, pi_V, pi_iters, pi_calls = policy_iteration(env_normal)
    end_time_pi = time.time()
    pi_time = end_time_pi - start_time_pi

    print("\n--- Policy Iteration Results ---")
    print(f"Number of iterations: {pi_iters}")
    # print(f"Total time taken: {pi_time:.2f} seconds")
    print(f"Total calls to get_transitions_at_time: {pi_calls}")
    print("Optimal Policy obtained.")
    
    # Evaluate Policy Iteration policy
    pi_mean_reward, pi_std_reward = evaluate_policy(env_normal, pi_policy)
    print(f"Mean reward over 20 episodes: {pi_mean_reward:.2f}")
    print(f"Standard deviation of reward: {pi_std_reward:.2f}")

    # Generate a GIF to visualize the optimal policy
    print("Generating GIF for Policy Iteration...")
    env_normal.get_gif(pi_policy, filename="policy_iteration.gif")


    # Run Value Iteration
    start_time_vi = time.time()
    vi_policy, vi_V, vi_iters, vi_calls = value_iteration(env_normal)
    end_time_vi = time.time()
    vi_time = end_time_vi - start_time_vi
    
    print("\n--- Value Iteration Results ---")
    print(f"Number of iterations: {vi_iters}")
    # print(f"Total time taken: {vi_time:.2f} seconds")
    print(f"Total calls to get_transitions_at_time: {vi_calls}")
    print("Optimal Policy obtained.")

    # Evaluate Value Iteration policy
    vi_mean_reward, vi_std_reward = evaluate_policy(env_normal, vi_policy)
    print(f"Mean reward over 20 episodes: {vi_mean_reward:.2f}")
    print(f"Standard deviation of reward: {vi_std_reward:.2f}")

    # Generate a GIF to visualize the optimal policy
    print("Generating GIF for Value Iteration...")
    env_normal.get_gif(vi_policy, filename="value_iteration.gif")

    # Compare the results
    print("\n--- Comparison ---")
    print(f"Policies are equal: {np.array_equal(pi_policy, vi_policy)}")
    # print(f"Policy Iteration Policy: {pi_policy}")
    # print(f"Value Iteration Policy: {vi_policy}")
    print(f"Value functions are equal (up to threshold): {np.allclose(pi_V, vi_V, atol=1e-6)}")
    print(f"Policy Iteration: {pi_iters} iterations, {pi_calls} transition calls.")
    print(f"Value Iteration: {vi_iters} iterations, {vi_calls} transition calls.")
    
    print("\n--- Analysis with different discount factors ---")
    discount_factors = [0.3, 0.5, 0.95]
    for gamma_val in discount_factors:
        print(f"\nAnalyzing with gamma = {gamma_val}")
        
        # Policy Iteration with new gamma
        pi_policy_new, pi_V_new, pi_iters_new, pi_calls_new = policy_iteration(env_normal, gamma=gamma_val)
        pi_mean_reward_new, pi_std_reward_new = evaluate_policy(env_normal, pi_policy_new)
        
        print("Policy Iteration:")
        print(f"  Iterations: {pi_iters_new}")
        print(f"  Transition calls: {pi_calls_new}")
        print(f"  Mean reward: {pi_mean_reward_new:.2f}")
        print(f"  Std dev reward: {pi_std_reward_new:.2f}")
        
        # Value Iteration with new gamma
        vi_policy_new, vi_V_new, vi_iters_new, vi_calls_new = value_iteration(env_normal, gamma=gamma_val)
        vi_mean_reward_new, vi_std_reward_new = evaluate_policy(env_normal, vi_policy_new)

        print("Value Iteration:")
        print(f"  Iterations: {vi_iters_new}")
        print(f"  Transition calls: {vi_calls_new}")
        print(f"  Mean reward: {vi_mean_reward_new:.2f}")
        print(f"  Std dev reward: {vi_std_reward_new:.2f}")
        
        print("Comparison:")
        print(f"Policies are equal: {np.array_equal(pi_policy_new, vi_policy_new)}")
        # print(f"Policy Iteration Policy: {pi_policy}")
        # print(f"Value Iteration Policy: {vi_policy}")
        print(f"Value functions are equal (up to threshold): {np.allclose(pi_V_new, vi_V_new, atol=1e-6)}")
