import numpy as np
from or_gym.envs.classic_or.knapsack import OnlineKnapsackEnv
import matplotlib.pyplot as plt
from scipy.stats import mode
import numpy as np
import seaborn as sns


class ValueIterationOnlineKnapsack:
    def __init__(self, env, gamma=0.95, epsilon=1e-4):
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.V = {}              # value function: (weight, item_idx) -> value
        self.policy = {}         # policy: (weight, item_idx) -> action
        
        self.max_w = int(self.env.max_weight)
        self.N = int(self.env.N)
        
        self.item_weights = np.array(self.env.item_weights)
        self.item_values = np.array(self.env.item_values)
        self.item_probs = np.array(self.env.item_probs)

    def get_reward_and_done(self, current_weight, item_idx, action):
        """
        Computes reward and termination flag for taking `action`
        at state (current_weight, item_idx).
        """
        # weight = self.item_weights[item_idx]
        # value  = self.item_values[item_idx]
        # if action == 1:  # choose item
        #     if current_weight + weight <= self.max_w:
        #         reward = value
        #         done = (item_idx == self.N - 1)
        #         new_weight = current_weight + weight
        #     else:
        #         # invalid action → no reward, episode ends
        #         reward = 0
        #         done = True
        #         new_weight = current_weight
        # else:  # action == 0 (skip item)
        #     reward = 0
        #     done = (item_idx == self.N - 1)
        #     new_weight = current_weight

        # return reward, done, new_weight
        wt = int(self.item_weights[item_idx])
        val = float(self.item_values[item_idx])
        if int(action) == 0:
            return 0, False, current_weight
        else:
            if current_weight + wt <= self.max_w:
                if current_weight + wt == self.max_w:
                    return val, True, current_weight + wt
                else:
                    return val, False, current_weight + wt
            else:
                return 0, True, current_weight

    def value_iteration(self, max_iterations=1000):
        """
        Core value iteration loop.
        """
        # states = [(w, i) for w in range(self.max_w + 1)
        #                   for i in range(self.N+1)]
        states = [(w, i) for w in range(self.max_w,-1,-1)
                          for i in range(self.N,-1,-1)]

        # initialize values
        for s in states:
            self.V[s] = 0

        for _ in range(max_iterations):
            delta = 0
            for (w, i) in states:
                if i >= self.N:  # no more items left
                    continue

                values = []
                for action in [0, 1]:
                    reward, done, new_w = self.get_reward_and_done(w, i, action)
                    if done:
                        val = reward
                    else:
                        val = reward + self.gamma * self.V[(new_w, i+1)]
                    values.append(val)

                max_val = max(values)
                delta = max(delta, abs(self.V[(w, i)] - max_val))
                self.V[(w, i)] = max_val
                self.policy[(w, i)] = np.argmax(values)

            if delta < self.epsilon:
                break
            print("Number of iterations:", _)

    def get_action(self, state):
        """
        Returns the optimal action for a given state.
        """
        if isinstance(state, dict):
            w = int(state['state'][0])
            i = int(state['state'][1])
        else:
            w = int(state[0])
            i = int(state[1])

        return self.policy.get((w, i), 0)  # default to skip


class PolicyIterationOnlineKnapsack:
    def __init__(self, env, gamma=0.95, epsilon=1e-4, eval_iterations=1000):
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.eval_iterations = eval_iterations
        
        # environment parameters used by the DP solver
        self.max_w = int(self.env.max_weight)
        self.N = int(self.env.N)

        # value function V(current_weight, item_index)
        self.V = np.zeros((self.max_w + 1, self.N), dtype=np.float64)

        # deterministic policy: 0=reject, 1=accept
        # initialize to reject everything (safe baseline)
        self.policy = np.zeros((self.max_w + 1, self.N), dtype=np.int8)

        # copy item params for fast access
        self.item_weights = np.array(self.env.item_weights)
        self.item_values = np.array(self.env.item_values)
        self.item_probs = np.array(self.env.item_probs)

    def get_reward_and_done(self, current_weight, item_idx, action):
        wt = int(self.item_weights[item_idx])
        val = float(self.item_values[item_idx])
        if int(action) == 0:
            return 0.0, False
        else:
            if current_weight + wt <= self.max_w:
                if current_weight + wt == self.max_w:
                    return val, True
                else:
                    return val, False
            else:
                return 0.0, True
    
    def policy_evaluation(self):
        V = self.V
        pi = self.policy
        probs = self.item_probs
        wt_arr = self.item_weights
        val_arr = self.item_values
        W = self.max_w
        N = self.N
        gamma = self.gamma
        eps = self.epsilon

        # ensure terminal row remains zero
        V[W, :] = 0.0

        for it in range(self.eval_iterations):
            # EV[w] = E_{next_item}[ V[w, next_item] ] for each w
            EV = V.dot(probs)  # shape (W+1,)

            V_new = np.zeros_like(V)
            # iterate weights (vector across items inside_loop)
            for w in range(0, W):
                ev_reject = gamma * EV[w]  # scalar expected next-value if reject
                # prepare accept-case arrays across items
                w2 = w + wt_arr                        # new weight if accept this item
                fit_mask = (w2 <= W)                   # which items fit
                rewards_accept = val_arr * fit_mask    # reward only if fits

                # next-value after accept: EV[w2] for fit items; 0 otherwise (terminal or no-fit)
                EV_w2 = np.zeros_like(rewards_accept, dtype=np.float64)
                fit_inds = np.where(fit_mask)[0]
                if fit_inds.size > 0:
                    EV_w2[fit_inds] = EV[w2[fit_inds].astype(int)]

                q_accept = rewards_accept + gamma * EV_w2   # shape (N,)
                q_reject = np.full(N, ev_reject, dtype=np.float64)

                choose_accept = (pi[w, :] == 1)
                V_new[w, :] = np.where(choose_accept, q_accept, q_reject)

            # terminal row stays zero
            V_new[W, :] = 0.0
            delta = np.max(np.abs(V_new - V))
            V = V_new
            self.V = V
            if delta < eps:
                break


    def policy_improvement(self):
        V = self.V
        probs = self.item_probs
        wt_arr = self.item_weights
        val_arr = self.item_values
        W = self.max_w
        N = self.N
        gamma = self.gamma

        EV = V.dot(probs)  # expected future value per weight (W+1,)

        new_policy = np.zeros_like(self.policy)
        new_policy[W, :] = 0  # terminal row stays reject
        policy_stable = True

        for w in range(0, W):
            ev_reject = gamma * EV[w]
            w2 = w + wt_arr
            fit_mask = (w2 <= W)
            rewards_accept = val_arr * fit_mask

            EV_w2 = np.zeros_like(rewards_accept, dtype=np.float64)
            fit_inds = np.where(fit_mask)[0]
            if fit_inds.size > 0:
                EV_w2[fit_inds] = EV[w2[fit_inds].astype(int)]

            q_accept = rewards_accept + gamma * EV_w2
            q_reject = np.full(N, ev_reject, dtype=np.float64)

            choose_accept = q_accept > q_reject
            new_policy[w, :] = choose_accept.astype(np.int8)

            if not np.array_equal(new_policy[w, :], self.policy[w, :]):
                policy_stable = False

        self.policy = new_policy
        return policy_stable


    def run_policy_iteration(self, max_iterations=1000):
        for it in range(max_iterations):
            self.policy_evaluation()
            stable = self.policy_improvement()
            if stable:
                break
        return self.policy, self.V

    def get_action(self, state):
        if isinstance(state, dict):
            st = state.get('state', state)
        else:
            st = state

        # some gym variants return (obs, info) from reset; if so accept that tuple/list
        if isinstance(st, (tuple, list)):
            st = st[0]

        w = int(st[0])
        i = int(st[1])
        if w > self.max_w:
            return 0
        return int(self.policy[w, i])






if __name__=="__main__":
    env=OnlineKnapsackEnv()
    
    # Initialize Value Iteration agent
    agent = ValueIterationOnlineKnapsack(env)
    agent.value_iteration()
    
    
    state=env._RESET()
    print(f"State for OnlineKnapsackEnv {state}")

    total_reward = 0
    done = False


    
    ###################### Random sampling #####################################################

    print("Starting Online Knapsack Simulation")
    print("Initial state:", state)

    # Run simulation until episode ends
    while not done:
        # Choose an action randomly: 0 (reject) or 1 (accept)
        # action = env.sample_action()
        action = agent.get_action(state)
        state, reward, done, _ = env.step(action)
        
        print(action)
        # Take a step in the environment
        next_state, reward, done, info = env.step(action)
        total_reward += reward
        print(f"Action: {'Accept' if action == 1 else 'Reject'} | Reward: {reward} | Next state: {next_state} | Done: {done}")
        # exit()
    print(f"Episode finished. Total reward: {total_reward}")
    
    
    
# if __name__ == "__main__":
#     seeds = [0, 1, 2, 3, 4]
#     results = []
#     accum_values_per_seed = []
#     value_functions = []


#     for seed in seeds:
#         print(f"\n=== SEED {seed} ===")
#         env = OnlineKnapsackEnv()
#         # try gymnasium style seeded reset if available
#         try:
#             env.reset(seed=seed)
#         except TypeError:
#             # fallback to older env.seed interface
#             try:
#                 env.seed(seed)
#                 env.reset()
#             except Exception:
#                 env.reset()

#         solver = PolicyIterationOnlineKnapsack(env)
#         print("Running policy iteration (this may take a bit)...")
#         solver.run_policy_iteration(max_iterations=200)
#         print("Policy iteration done.")

#         # Evaluate the final policy for one episode (same seed)
#         eval_env = OnlineKnapsackEnv()
#         try:
#             state = eval_env.reset(seed=seed)
#         except TypeError:
#             try:
#                 eval_env.seed(seed)
#                 state = eval_env.reset()
#             except Exception:
#                 state = eval_env.reset()

#         # normalize observation shape
#         if isinstance(state, (tuple, list)):
#             obs = state[0]
#         else:
#             obs = state

#         total_value = 0.0
#         values_over_time = []
#         done = False
#         steps = 0
#         # run until done or the env.step_limit (the env file sets step_limit=50 by default)
#         while not done and steps < eval_env.step_limit + 5:
#             action = solver.get_action(obs)
#             step_ret = eval_env.step(action)
#             # gym classic: (obs, reward, done, info)
#             # gymnasium: (obs, reward, terminated, truncated, info)
#             if len(step_ret) == 4:
#                 next_obs, reward, done, info = step_ret
#             else:
#                 next_obs, reward, terminated, truncated, info = step_ret
#                 done = terminated or truncated
#             total_value += float(reward)
#             values_over_time.append(total_value)
#             obs = next_obs
#             steps += 1

#         print(f"Seed {seed} final knapsack value (eval): {total_value}")
#         results.append((seed, total_value))
#         accum_values_per_seed.append(values_over_time)
#         value_functions.append(solver.V.copy())