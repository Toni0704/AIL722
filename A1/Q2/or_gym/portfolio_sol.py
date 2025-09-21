import numpy as np
import itertools
from collections import deque
import matplotlib.pyplot as plt
from scipy.stats import mode
import sys
import copy
import time
import random

# random.seed(42)       
# np.random.seed(42) 
from or_gym.envs.finance.discrete_portfolio_opt import DiscretePortfolioOptEnv

class ValueIterationPortfolioOpt:
    def __init__(self, env, gamma = 1):
        self.env = env
        self.gamma = gamma
        
        self.max_cash = 160
        self.max_holdings = self.env.holding_limit[0]
        self.step_limit = self.env.step_limit
        self.prices = self.env.asset_price_means.flatten()
        
        # V[t, c, h]: Max wealth achievable from time t with c cash and h holdings
        self.V = np.zeros((self.step_limit + 1, self.max_cash + 1, self.max_holdings + 1))
        self.policy = np.zeros((self.step_limit, self.max_cash + 1, self.max_holdings + 1), dtype=int)
        
        self.actions = list(range(-self.env.lot_size, self.env.lot_size + 1))
        
    def value_it_train(self):
        print("Starting Value Iteration Training...")
        start_time = time.time()
        
        # History of V(s0) to show how expected wealth grows as horizon increases
        v_s0_history = []

        for c in range(self.max_cash + 1):
            for h in range(self.max_holdings + 1):
                self.V[self.step_limit, c, h] = c + h * self.prices[self.step_limit - 1]
        
        for t in range(self.step_limit - 1, -1, -1):
            for c in range(self.max_cash + 1):
                for h in range(self.max_holdings + 1):
                    best_value = -np.inf
                    best_action = 0
                    for a in self.actions:
                        if not self._is_action_valid(a, c, h, self.prices[t]):
                            continue
                        next_c, next_h = self._get_next_state(a, c, h, self.prices[t])
                        q_value = self.gamma * self.V[t+1, next_c, next_h]
                        if q_value > best_value:
                            best_value = q_value
                            best_action = a
                    self.V[t, c, h] = best_value
                    self.policy[t, c, h] = best_action
            # Record V(s0) after each time step's values are computed
            v_s0_history.append(self.V[0, self.env.initial_cash, 0])
                    
        end_time = time.time()
        print(f"Value Iteration finished in {end_time - start_time:.4f} seconds.")
        # Reverse history as it was built backwards
        return end_time - start_time, list(reversed(v_s0_history))

    def _is_action_valid(self, action, cash, holdings, price):
        if action < 0: 
            return holdings >= abs(action)
        elif action > 0:
            cost_of_purchase = (price + self.env.buy_cost[0]) * action
            return cash >= cost_of_purchase and (holdings + action) <= self.max_holdings
        # Hold action
        return True
    
    def _get_next_state(self, action, cash, holdings, price):
        next_cash, next_holdings = cash, holdings
        if action < 0:
            next_cash += (price - self.env.sell_cost[0]) * abs(action)
            next_holdings -= abs(action)
        elif action > 0:
            next_cash -= (price + self.env.buy_cost[0]) * action
            next_holdings += action
            
        # Clip to ensure they stay within the discretized bounds
        return int(np.clip(next_cash, 0, self.max_cash)), int(np.clip(next_holdings, 0, self.max_holdings))
    
class PolicyIterationPortfolioOpt:
    def __init__(self, env, gamma = 1):
        self.env = env
        self.gamma = gamma

        self.max_cash = 160
        self.max_holdings = self.env.holding_limit[0]
        self.step_limit = self.env.step_limit
        self.prices = self.env.asset_price_means.flatten()

        self.V = np.zeros((self.step_limit + 1, self.max_cash + 1, self.max_holdings + 1))
        self.policy = np.zeros((self.step_limit, self.max_cash + 1, self.max_holdings + 1), dtype=int)

        self.actions = list(range(-self.env.lot_size, self.env.lot_size + 1))
        
        # Use the helper methods from the VI class
        self._vi_helpers = ValueIterationPortfolioOpt(env)
    
    def policy_it_train(self, max_iterations=1000):
        print("\nStarting Policy Iteration...")
        start_time = time.time()
        wealth_history = []
        for i in range(max_iterations):
            print(f"Policy Iteration cycle {i+1}")
            self.policy_evaluation()
            policy_stable = self.policy_improvement()
            
            # Evaluate current policy and record final wealth
            _, _, current_wealth = evaluate_agent(self.env, self)
            wealth_history.append(current_wealth[-1])
            
            if policy_stable:
                print(f"Policy Iteration converged after {i+1} cycles.")
                break
        
        end_time = time.time()
        print(f"Policy Iteration finished in {end_time - start_time:.4f} seconds.")
        return end_time - start_time, wealth_history
    
    def policy_evaluation(self):
        for c in range(self.max_cash + 1):
            for h in range(self.max_holdings + 1):
                self.V[self.step_limit, c, h] = c + h * self.prices[self.step_limit - 1]
        
        for t in range(self.step_limit - 1, -1, -1):
            for c in range(self.max_cash + 1):
                for h in range(self.max_holdings + 1):
                    action = self.policy[t, c, h]
                    next_c, next_h = self._vi_helpers._get_next_state(action, c, h, self.prices[t])
                    self.V[t, c, h] = self.V[t + 1, next_c, next_h]
                    
    def policy_improvement(self):
        policy_stable = True
        old_policy = self.policy.copy()
        
        for t in range(self.step_limit - 1, -1, -1):
            for c in range(self.max_cash + 1):
                for h in range(self.max_holdings + 1):
                    best_value = -np.inf
                    best_action = 0
                    
                    for action in self.actions:
                        if not self._vi_helpers._is_action_valid(action, c, h, self.prices[t]):
                            continue
                        
                        next_c, next_h = self._vi_helpers._get_next_state(action, c, h, self.prices[t])
                        value = self.V[t + 1, next_c, next_h]
                        
                        if value > best_value:
                            best_value = value
                            best_action = action
                    
                    self.policy[t, c, h] = best_action
        
        if np.any(old_policy != self.policy):
            policy_stable = False
        
        return policy_stable
    
class PolicyIterationForAnalysis(PolicyIterationPortfolioOpt):
    def __init__(self, env, gamma = 1, epsilon=1e-2):
        super().__init__(env, gamma)
        self.epsilon = epsilon
    
    def train(self, max_iterations=1000):
        """
        Runs Policy Iteration and tracks the max value difference at each cycle.
        """
        print("\nStarting Policy Iteration for Convergence Analysis...")
        start_time = time.time()
        
        deltas = []
        
        for i in range(max_iterations):
            V_old = self.V.copy()
            
            self.policy_evaluation()
            policy_stable = self.policy_improvement()
            
            delta = np.max(np.abs(self.V - V_old))
            deltas.append(delta)
            
            print(f"Cycle {i+1}: Max Value Difference (Delta) = {delta:.6f}")
            
            if delta < self.epsilon:
                print(f"Converged after {i+1} cycles")
                break
                
            if policy_stable:
                print(f"Policy stable after {i+1} cycles")
    
        else: 
            print(f"Policy Iteration did not converge within {max_iterations} iterations.")

        end_time = time.time()
        print(f"PI Analysis finished in {end_time - start_time:.4f} seconds.")
        return end_time - start_time, deltas
        
        
def evaluate_agent(env, agent):
    """
    Runs one episode with the trained agent's policy.
    """
    state = env.reset()
    done = False
    
    cash_history = [state[0]]
    holdings_history = [state[2]]
    wealth_history = [state[0] + state[1] * state[2]]
    
    for t in range(env.step_limit):
        cash = int(np.clip(state[0], 0, agent.max_cash))
        holdings = int(np.clip(state[2], 0, agent.max_holdings))
        
        action = [agent.policy[t, cash, holdings]]
        state, _, done, _ = env.step(action)
        
        cash_history.append(state[0])
        holdings_history.append(state[2])
        wealth_history.append(state[0] + state[1] * state[2])
        
        if done:
            break

    return cash_history, holdings_history, wealth_history

def plot_evaluation(results, config_name, agent_name):
    """
    Plots the evolution of wealth, cash, and holdings for an episode.
    """
    cash_h, holdings_h, wealth_h = results
    
    fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(f"Evaluation on {config_name} using {agent_name}", fontsize=16)

    ax[0].plot(wealth_h, 'g-o', label='Total Wealth')
    ax[0].set_ylabel("Wealth")
    ax[0].legend()
    ax[0].grid(True)
    
    ax[1].plot(cash_h, 'b-o', label='Cash')
    ax[1].set_ylabel("Cash")
    ax[1].legend()
    ax[1].grid(True)
    
    ax[2].plot(holdings_h, 'r-o', label='Asset Holdings')
    ax[2].set_ylabel("Holdings")
    ax[2].set_xlabel("Time Step")
    ax[2].legend()
    ax[2].grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f"{config_name}_{agent_name}_evaluation.png")
    plt.close()

def plot_convergence(deltas, agent_name):
    """
    Plots the maximum value difference vs. iteration count.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(deltas) + 1), deltas, marker='o')
    plt.xlabel("Iteration Count (PI Cycle)")
    plt.ylabel("Maximum Value Difference (Delta)")
    plt.title(f"Convergence of {agent_name}")
    plt.yscale('log') # Use a log scale to see the convergence better
    plt.grid(True, which="both", ls="--")
    plt.tight_layout()
    plt.savefig(f"{agent_name}_convergence.png")
    plt.close()

def plot_training_wealth(wealth_history, config_name, agent_name):
    plt.figure(figsize=(10, 6))
    plt.plot(wealth_history, marker='o')
    title = f"Wealth Evolution During Training\n({agent_name} on {config_name})"
    xlabel = "Training Iteration"
    ylabel = "Final Wealth"
    if "Value Iteration" in agent_name:
        title = f"Expected Wealth V(s0) vs. Horizon\n({agent_name} on {config_name})"
        xlabel = "Horizon Length (Backward Time Step)"
        ylabel = "Expected Final Wealth V(s0)"
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{config_name.replace(' ', '_')}_{agent_name.replace(' ', '_')}_training_wealth.png")
    plt.close()

if __name__ == "__main__":
    # --- Problems 1 and 2 ---
    configs = {
        "Config 1": [1, 3, 5, 5, 4, 3, 2, 3, 5, 8],
        "Config 2": [2, 2, 2, 4, 2, 2, 4, 2, 2, 2],
        "Config 3": [4, 1, 4, 1, 4, 4, 4, 1, 1, 4]
    }

    for name, prices in configs.items():
        print(f"\n{'='*20} {name} {'='*20}")
        env = DiscretePortfolioOptEnv(prices=prices)

        # Test with different gamma values
        for gamma in [1.0, 0.999]:
            print(f"\n--- Gamma = {gamma} ---")
            
            # --- Problem 1: Value Iteration ---
            vi_agent = ValueIterationPortfolioOpt(env, gamma=gamma)
            vi_time, vi_wealth_hist = vi_agent.value_it_train()
            vi_results = evaluate_agent(env, vi_agent)
            print(f"VI Final Wealth: {vi_results[2][-1]:.2f}")
            print(f"VI Execution Time: {vi_time:.4f}s")
            plot_training_wealth(vi_wealth_hist, f"{name} Gamma {gamma}", "Value Iteration")
            plot_evaluation(vi_results, f"{name}_gamma_{gamma}", "Value Iteration")

            # --- Problem 2: Policy Iteration ---
            pi_agent = PolicyIterationPortfolioOpt(env, gamma=gamma)
            pi_time, pi_wealth_hist = pi_agent.policy_it_train()
            pi_results = evaluate_agent(env, pi_agent)
            print(f"PI Final Wealth: {pi_results[2][-1]:.2f}")
            print(f"PI Execution Time: {pi_time:.4f}s")
            plot_training_wealth(pi_wealth_hist, f"{name} Gamma {gamma}", "Policy Iteration")
            plot_evaluation(pi_results, f"{name}_gamma_{gamma}", "Policy Iteration")

    # --- Problem 3: Convergence Analysis in Stochastic Setting ---
    print(f"\n{'='*20} Problem 3: Convergence Analysis {'='*20}")
    # Initialize the environment with variance. The DP algorithm will use the
    # mean of the price distribution for its model.
    env_stochastic = DiscretePortfolioOptEnv(variance=1.0)
    print(f"Generated stochastic price sequence: {env_stochastic.asset_prices.flatten()}")
    

    pi_analysis_agent = PolicyIterationForAnalysis(env_stochastic, epsilon=1e-2)
    analysis_time, deltas = pi_analysis_agent.train()
    pi_results = evaluate_agent(env_stochastic, pi_analysis_agent)
    print(f"PI Final Wealth: {pi_results[2][-1]:.2f}")

    print(f"\nPI Analysis Execution Time: {analysis_time:.4f}s")
    plot_convergence(deltas, "Policy Iteration")

