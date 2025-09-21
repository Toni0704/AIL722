import numpy as np
from or_gym.envs.classic_or.knapsack import OnlineKnapsackEnv
import matplotlib.pyplot as plt
from scipy.stats import mode
import seaborn as sns
import time
import imageio


class ValueIterationOnlineKnapsack:
    def __init__(self, env, gamma=0.95, epsilon=1e-4):
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon

        self.max_weight = env.max_weight
        self.n_items = env.N
        self.step_limit = env.step_limit
        self.item_weights = env.item_weights
        self.item_values = env.item_values
        self.item_probs = env.item_probs
        
        self.V = np.zeros((self.step_limit + 1, self.max_weight + 1, self.n_items))

    def get_reward_and_done(self, current_weight, item_idx, action):
        pass

    def value_iteration(self, max_iterations=1000):
        for t in range(self.step_limit - 1, -1, -1):
            # The expected value of the next state (at t+1) is needed for calculations at time t
            expected_future_values = np.dot(self.V[t + 1], self.item_probs)
            for w in range(self.max_weight + 1):
                for i in range(self.n_items):
                    q_values = []
                    for a in [0, 1]:
                        if a==0:
                            q_value = self.gamma * expected_future_values[w]
                        else:
                            item_w = self.item_weights[i]
                            item_v = self.item_values[i]
                            if w + item_w <= self.max_weight:
                                next_w = w + item_w
                                # Next state is at t+1 with weight next_w.
                                q_value = item_v + self.gamma * expected_future_values[next_w]
                            else:
                                q_value = -np.inf
                                
                        q_values.append(q_value)
                        
                    self.V[t, w, i] = np.max(q_values)

    def get_action(self, state, time_step):
        current_weight, _, item_weight, item_value = state['state']

        # We need the expected values from the next time step to make the decision
        expected_future_values = np.dot(self.V[time_step + 1], self.item_probs)
        
        q_values = []
        for a in [0, 1]:
            if a==0:
                q_value = self.gamma * expected_future_values[current_weight]
            else:
                if current_weight + item_weight <= self.max_weight:
                    next_w = current_weight + item_weight
                    q_value = item_value + self.gamma * expected_future_values[next_w]
                else:
                    q_value = -np.inf
            q_values.append(q_value)
            
        return np.argmax(q_values)

class PolicyIterationOnlineKnapsack:
    def __init__(self, env, gamma=0.95, epsilon=1e-4, eval_iterations=1000):
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.eval_iterations = eval_iterations

        self.max_weight = self.env.max_weight
        self.n_items = self.env.N
        self.step_limit = self.env.step_limit
        self.item_weights = self.env.item_weights
        self.item_values = self.env.item_values
        self.item_probs = self.env.item_probs
        
        self.V = np.zeros((self.step_limit + 1, self.max_weight + 1, self.n_items))
        self.policy = np.zeros((self.step_limit, self.max_weight + 1, self.n_items), dtype=int)

    def get_reward_and_done(self, current_weight, item_idx, action):
        pass
    
    def policy_evaluation(self):
        for t in range(self.step_limit - 1, -1, -1):
            expected_future_values = np.dot(self.V[t + 1], self.item_probs)
            for w in range(self.max_weight + 1):
                for i in range(self.n_items):
                    a = self.policy[t, w, i]
                    if a==0:
                        self.V[t, w, i] = self.gamma * expected_future_values[w]
                    else:
                        item_w = self.item_weights[i]
                        item_v = self.item_values[i]
                        if w + item_w <= self.max_weight:
                            next_w = w + item_w
                            self.V[t, w, i] = item_v + self.gamma * expected_future_values[next_w]
                        else:
                            self.V[t, w, i] = -np.inf


    def policy_improvement(self):
        policy_stable = True
        old_policy = self.policy.copy()

        for t in range(self.step_limit - 1, -1, -1):
            expected_future_values = np.dot(self.V[t + 1], self.item_probs)
            for w in range(self.max_weight + 1):
                for i in range(self.n_items):
                    q_reject = self.gamma * expected_future_values[w]
                    item_w = self.item_weights[i]
                    item_v = self.item_values[i]
                    if w + item_w <= self.max_weight:
                        next_w = w + item_w
                        q_accept = item_v + self.gamma * expected_future_values[next_w]
                    else:
                        q_accept = -np.inf

                    if q_accept > q_reject:
                        self.policy[t, w, i] = 1
                    else:
                        self.policy[t, w, i] = 0

        if np.any(old_policy != self.policy):
            policy_stable = False

        return policy_stable

    def run_policy_iteration(self, max_iterations=1000):
        start_time = time.time()
        for iteration in range(max_iterations):
            print(f"Policy Iteration - Iteration {iteration+1}")
            self.policy_evaluation()
            policy_stable = self.policy_improvement()
            if policy_stable:
                break
        end_time = time.time()
        print(f"Policy Iteration completed in {end_time - start_time:.2f} seconds")

    def get_action(self, state, time_step):
        current_weight, current_item_idx, _, _ = state['state']
        return self.policy[time_step, current_weight, current_item_idx]



def evaluate_agent(env, agent, seed):
    """
    Evaluates a trained agent on the environment for one episode.
    Returns final reward, knapsack value history, and final knapsack weight.
    """
    env.set_seed(seed)
    state = env.reset()
    print("Initial State:", state)
    done = False
    total_reward = 0
    knapsack_value_history = [0]
    time_step = 0

    while not done:
        action = agent.get_action(state, time_step)
        state, reward, done, _ = env.step(action)
        total_reward += reward
        knapsack_value_history.append(total_reward)
        time_step += 1

    final_weight = state['state'][0]
    return total_reward, knapsack_value_history, final_weight

def plot_evaluation_curves(results, title):
    """
    Plots the knapsack value over time for different seeds.
    """
    plt.figure(figsize=(12, 7))
    for i, (seed, history) in enumerate(results):
        plt.plot(history, label=f'Seed {seed}')
    plt.xlabel('Time Step')
    plt.ylabel('Total Knapsack Value')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{title.replace(' ', '_')}.png")
    plt.close()

def plot_heatmap(value_function, env, seed, time_step=None, filename=''):
    """
    Plots heatmaps of the value function. Can plot a 2D slice of a 3D value
    function if time_step is provided (e.g., for finite-horizon agents).
    """
    # If the value function is 3D (t, w, i), take a slice.
    if value_function.ndim == 3:
        if time_step is None:
            time_step = 0 # Default to showing value at the beginning of the episode
        plot_title = f'Value Function Heatmaps (t={time_step}, Seed {seed})'
        vf_slice = value_function[time_step]
    else:
        plot_title = f'Stationary Value Function Heatmaps (Seed {seed})'
        vf_slice = value_function

    item_weights = env.item_weights
    item_values = env.item_values
    item_ratios = item_values / (item_weights + 1e-6)
    
    sort_idx_w = np.argsort(item_weights)
    sort_idx_v = np.argsort(item_values)
    sort_idx_r = np.argsort(item_ratios)
    
    V_sorted_w = vf_slice[:, sort_idx_w]
    V_sorted_v = vf_slice[:, sort_idx_v]
    V_sorted_r = vf_slice[:, sort_idx_r]

    fig, axes = plt.subplots(1, 3, figsize=(24, 7), sharey=True)
    fig.suptitle(plot_title, fontsize=16)

    sns.heatmap(V_sorted_w, ax=axes[0], cmap='viridis', cbar_kws={'label': 'State Value'})
    axes[0].set_title('Sorted by Item Weight')
    axes[0].set_xlabel('Items (sorted)')
    axes[0].set_ylabel('Current Knapsack Weight')

    sns.heatmap(V_sorted_v, ax=axes[1], cmap='viridis', cbar_kws={'label': 'State Value'})
    axes[1].set_title('Sorted by Item Value')
    axes[1].set_xlabel('Items (sorted)')

    sns.heatmap(V_sorted_r, ax=axes[2], cmap='viridis', cbar_kws={'label': 'State Value'})
    axes[2].set_title('Sorted by Value/Weight Ratio')
    axes[2].set_xlabel('Items (sorted)')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(filename if filename else f"{plot_title.replace(' ', '_')}.png")
    plt.close()

def plot_heatmap_gif(value_function, env, seed, filename='value_function_evolution.gif'):
        """
        Plots heatmaps of the value function over all time steps and saves as a GIF.
        """
        images = []
        for t in range(value_function.shape[0]):
            vf_slice = value_function[t]
            item_weights = env.item_weights
            item_values = env.item_values
            item_ratios = item_values / (item_weights + 1e-6)

            sort_idx_w = np.argsort(item_weights)
            sort_idx_v = np.argsort(item_values)
            sort_idx_r = np.argsort(item_ratios)

            V_sorted_w = vf_slice[:, sort_idx_w]
            V_sorted_v = vf_slice[:, sort_idx_v]
            V_sorted_r = vf_slice[:, sort_idx_r]

            fig, axes = plt.subplots(1, 3, figsize=(24, 7), sharey=True)
            fig.suptitle(f'Value Function Heatmaps (t={t}, Seed {seed})', fontsize=16)

            sns.heatmap(V_sorted_w, ax=axes[0], cmap='viridis', cbar_kws={'label': 'State Value'})
            axes[0].set_title('Sorted by Item Weight')
            axes[0].set_xlabel('Items (sorted)')
            axes[0].set_ylabel('Current Knapsack Weight')

            sns.heatmap(V_sorted_v, ax=axes[1], cmap='viridis', cbar_kws={'label': 'State Value'})
            axes[1].set_title('Sorted by Item Value')
            axes[1].set_xlabel('Items (sorted)')

            sns.heatmap(V_sorted_r, ax=axes[2], cmap='viridis', cbar_kws={'label': 'State Value'})
            axes[2].set_title('Sorted by Value/Weight Ratio')
            axes[2].set_xlabel('Items (sorted)')

            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            # Save to buffer
            fig.canvas.draw()
            # Get RGBA buffer and convert to RGB
            buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype='uint8')
            buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
            
            image = buf[:, :, :3]
            images.append(image)
            plt.close(fig)

        imageio.mimsave(filename, images, fps=2)
        print(f"GIF saved as {filename}")


if __name__ == "__main__":
    seeds = [1, 2, 3, 4, 5]
    env = OnlineKnapsackEnv()
    
    # --- Finite-Horizon Value Iteration ---
    fh_vi_final_rewards = []
    fh_vi_value_histories = []
    last_fh_vi_agent = None
    for seed in seeds:
        # np.random.seed(seed)
        # env = OnlineKnapsackEnv()
        print(f"\n--- Running Finite-Horizon Value Iteration for Seed: {seed} ---")
        env.set_seed(seed)
        env.reset()
        fh_vi_agent = ValueIterationOnlineKnapsack(env)
        fh_vi_agent.value_iteration()
        final_reward, history, final_wt  = evaluate_agent(env, fh_vi_agent, seed)
        print(f"Seed {seed}: Final Knapsack Value = {final_reward}, Final Knapsack Weight = {final_wt}")
        fh_vi_final_rewards.append(final_reward)
        fh_vi_value_histories.append((seed, history))
        if seed == seeds[-1]:
            last_fh_vi_agent = fh_vi_agent

    print("\n\n--- Finite-Horizon Value Iteration Results ---")
    for seed, reward in zip(seeds, fh_vi_final_rewards):
        print(f"Seed {seed}: Final Knapsack Value = {reward}")

    plot_evaluation_curves(fh_vi_value_histories, 'Finite-Horizon VI evolution')
    # Plot the heatmap for the value function at the start of the episode (t=0)
    plot_heatmap(last_fh_vi_agent.V, env, seeds[-1], time_step=0, filename='heatmap_VI_t=0.png')
    # Plot GIF for Value Iteration agent
    # plot_heatmap_gif(last_fh_vi_agent.V, env, seeds[-1], filename='value_function_evolution.gif')

    # --- Finite-Horizon Policy Iteration ---
    fh_pi_final_rewards = []
    fh_pi_value_histories = []
    last_fh_pi_agent = None
    for seed in seeds:
        # np.random.seed(seed)
        # env = OnlineKnapsackEnv()
        print(f"\n--- Running Finite-Horizon Policy Iteration for Seed: {seed} ---")
        env.set_seed(seed)
        env.reset()
        fh_pi_agent = PolicyIterationOnlineKnapsack(env)
        fh_pi_agent.run_policy_iteration()
        final_reward, history, final_weight = evaluate_agent(env, fh_pi_agent, seed)
        print(f"Seed {seed}: Final Knapsack Value = {final_reward}, Final Knapsack Weight = {final_weight}")
        fh_pi_final_rewards.append(final_reward)
        fh_pi_value_histories.append((seed, history))
        if seed == seeds[-1]:
            last_fh_pi_agent = fh_pi_agent

    print("\n\n--- Finite-Horizon Policy Iteration Results ---")
    for seed, reward in zip(seeds, fh_pi_final_rewards):
        print(f"Seed {seed}: Final Knapsack Value = {reward}")

    plot_evaluation_curves(fh_pi_value_histories, 'Finite-Horizon PI evolution')
    # # Plot the heatmap for the value function at the start of the episode (t=0)
    plot_heatmap(last_fh_pi_agent.V, env, seeds[-1], time_step=0, filename='heatmap_PI_t=0.png')
    # Plot GIF for Policy Iteration agent
    # plot_heatmap_gif(last_fh_pi_agent.V, env, seeds[-1], filename='policy_iteration_value_function.gif')
    
    # --- Finite-Horizon Value Iteration with Different Step Limits ---
    step_limits = [10, 50, 500]
    seed = 42  # Use a single seed for consistency

    for steps in step_limits:
        print(f"\n--- Running Value Iteration with Step Limit = {steps} ---")
        env = OnlineKnapsackEnv(step_limit=steps)
        env.set_seed(seed)
        env.reset()
        vi_agent = ValueIterationOnlineKnapsack(env)
        vi_agent.value_iteration()
        print(f"Plotting heatmap for Value Iteration with step_limit={steps}")
        plot_heatmap(vi_agent.V, env, seed, time_step=0, filename=f'heatmap_VI_steps_{steps}_t=0.png')
        # plot_heatmap_gif(vi_agent.V, env, seed, filename=f'value_function_evolution_steps_{steps}.gif')

