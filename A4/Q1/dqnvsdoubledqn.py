import numpy as np
if not hasattr(np, "bool8"):
    # Provide alias for code that expects np.bool8
    np.bool8 = np.bool_

# Standard imports
import os
import random
import json
import math
from collections import deque, namedtuple
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym


import torch
import torch.nn as nn
import torch.optim as optim

# ---------------------------
# Paths
# ---------------------------
os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# ---------------------------
# Hyperparameters
# ---------------------------
ENV_NAME = "LunarLander-v2"
SEED = 42
GAMMA = 0.99
LR = 1e-3
BATCH_SIZE = 64
REPLAY_SIZE = 100_000
MIN_REPLAY_SIZE = 1_000
TARGET_UPDATE_FREQ = 1000   # steps (hard copy)
MAX_TRAIN_STEPS = 200_000
EPS_START = 1.0
EPS_END = 0.01
# Exponential decay time constant
EPS_DECAY_TAU = 50_000.0

HIDDEN = 128
SAVE_EVERY_EPISODES = 50

# ---------------------------
# Device (supports CUDA, MPS (mac), CPU)
# ---------------------------
if torch.cuda.is_available():
    device = torch.device("cuda")
elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"Using device: {device}")

# ---------------------------
# Utilities: seeding + helper for reset/step
# ---------------------------
def set_seed_env(env, seed=SEED):
    """Seed numpy, random, torch and the gym env (works with gymnasium or older gym)."""
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    # seed the environment using the modern API if available
    env.reset(seed=seed)
    try:
        env.action_space.seed(seed)
    except Exception:
        pass

def robust_reset(env, seed=None):
    """Return observation after reset; handles gym/gymnasium return shapes."""
    if seed is not None:
        res = env.reset(seed=seed)
    else:
        res = env.reset()
    # gymnasium returns (obs, info), older gym returns obs
    if isinstance(res, tuple) or isinstance(res, list):
        return res[0]
    return res

def robust_step(env, action):
    """
    Step the environment and return (next_state, reward, done, info).
    Works for both:
      - legacy Gym: (obs, reward, done, info)
      - Gymnasium: (obs, reward, terminated, truncated, info)
    """
    out = env.step(action)
    if len(out) == 5:
        next_state, reward, terminated, truncated, info = out
        done = bool(terminated or truncated)
    elif len(out) == 4:
        next_state, reward, done, info = out
        done = bool(done)
    else:
        # handle unexpected shapes robustly
        next_state = out[0]
        reward = out[1]
        if len(out) >= 5:
            terminated = out[2]
            truncated = out[3]
            done = bool(terminated or truncated)
            info = out[4] if len(out) > 4 else {}
        elif len(out) == 4:
            done = bool(out[2])
            info = out[3]
        else:
            raise RuntimeError(f"Unexpected env.step return length: {len(out)}")
    return next_state, reward, done, info

# ---------------------------
# Q-network
# ---------------------------
class QNetwork(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions)
        )

    def forward(self, x):
        return self.net(x)

# ---------------------------
# Replay buffer
# ---------------------------
Transition = namedtuple('Transition', ('s', 'a', 'r', 's2', 'done'))

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return Transition(*zip(*batch))

    def __len__(self):
        return len(self.buffer)

# ---------------------------
# Agent (supports DQN and Double DQN)
# ---------------------------
class DQNAgent:
    def __init__(self, obs_dim, n_actions, double=False):
        self.n_actions = n_actions
        self.online = QNetwork(obs_dim, n_actions).to(device)
        self.target = QNetwork(obs_dim, n_actions).to(device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = optim.Adam(self.online.parameters(), lr=LR)
        self.replay = ReplayBuffer(REPLAY_SIZE)
        self.double = double
        self.total_steps = 0

    def act(self, state, eps):
        if random.random() < eps:
            return random.randrange(self.n_actions)
        state_v = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        q_vals = self.online(state_v)
        return int(torch.argmax(q_vals, dim=1).item())

    def push(self, *args):
        self.replay.push(*args)

    def update(self):
        if len(self.replay) < MIN_REPLAY_SIZE:
            return None

        batch = self.replay.sample(BATCH_SIZE)
        s = torch.tensor(np.array(batch.s), dtype=torch.float32, device=device)
        a = torch.tensor(batch.a, dtype=torch.int64, device=device).unsqueeze(1)
        r = torch.tensor(batch.r, dtype=torch.float32, device=device).unsqueeze(1)
        s2 = torch.tensor(np.array(batch.s2), dtype=torch.float32, device=device)
        done = torch.tensor(batch.done, dtype=torch.float32, device=device).unsqueeze(1)

        # current Q
        q_values = self.online(s).gather(1, a)  # (B,1)

        # compute target
        with torch.no_grad():
            if self.double:
                # actions chosen by online network
                next_online_q = self.online(s2)
                best_actions = torch.argmax(next_online_q, dim=1, keepdim=True)
                next_target_q = self.target(s2).gather(1, best_actions)
            else:
                # standard DQN: max over target network
                next_target_q = self.target(s2).max(dim=1, keepdim=True)[0]

            target_q = r + GAMMA * (1.0 - done) * next_target_q

        loss = nn.functional.mse_loss(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()

        return loss.item()

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())

    def save(self, path):
        torch.save({
            'online_state': self.online.state_dict(),
            'target_state': self.target.state_dict(),
            'optimizer': self.optimizer.state_dict()
        }, path)

    def load(self, path):
        d = torch.load(path, map_location=device)
        self.online.load_state_dict(d['online_state'])
        self.target.load_state_dict(d.get('target_state', d['online_state']))
        self.optimizer.load_state_dict(d.get('optimizer', self.optimizer.state_dict()))

    def q_values(self, state):
        """Return numpy array of Q-values for a single state"""
        self.online.eval()
        with torch.no_grad():
            s_v = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            qv = self.online(s_v).cpu().numpy().squeeze(0)
        self.online.train()
        return qv

# ---------------------------
# Exponential epsilon helper (inline use only)
# ---------------------------
def get_epsilon(step, eps_start=EPS_START, eps_end=EPS_END, tau=EPS_DECAY_TAU):
    """Exponential decay: eps = eps_end + (eps_start - eps_end)*exp(-step/tau)"""
    return float(eps_end + (eps_start - eps_end) * math.exp(-float(step) / float(tau)))

# ---------------------------
# Training loop (shared for both agents)
# ---------------------------
def train(agent, env, num_steps=MAX_TRAIN_STEPS, run_name="agent"):
    total_rewards = []
    episode_reward = 0.0
    episode = 0

    # initial reset (seeded if desired)
    state = robust_reset(env, seed=SEED)

    # slight seed variation so two agents don't see same RNG trajectory if run sequentially
    set_seed_env(env, SEED + (0 if run_name == "dqn" else 100))

    losses = []
    steps = 0

    while steps < num_steps:
        eps = get_epsilon(agent.total_steps)
        action = agent.act(state, eps)

        next_state, reward, done, info = robust_step(env, action)

        agent.push(state, action, reward, next_state, float(done))
        state = next_state
        episode_reward += reward

        loss = agent.update()
        if loss is not None:
            losses.append(loss)

        agent.total_steps += 1
        steps += 1

        # target update (hard)
        if agent.total_steps % TARGET_UPDATE_FREQ == 0:
            agent.sync_target()

        if done:
            total_rewards.append(episode_reward)
            episode += 1
            if episode % 10 == 0:
                avg10 = np.mean(total_rewards[-10:])
                print(f"{run_name} episode {episode} steps {steps} reward {episode_reward:.2f} avg10 {avg10:.2f} eps {eps:.4f}")
            episode_reward = 0.0
            state = robust_reset(env)

            if episode % SAVE_EVERY_EPISODES == 0:
                agent.save(f"models/{run_name}.pt")

    # final save
    agent.save(f"models/{run_name}.pt")
    return total_rewards, losses

# ---------------------------
# Evaluation
# ---------------------------
def evaluate(agent, env, episodes=100, record_q_values=True, max_steps_per_ep=1000):
    rewards = []
    q_records = []
    for ep in range(episodes):
        state = robust_reset(env)
        ep_reward = 0.0
        ep_qs = []
        done = False
        steps = 0
        while not done and steps < max_steps_per_ep:
            qv = agent.q_values(state)
            ep_qs.append(qv.copy())
            action = int(np.argmax(qv))

            next_state, reward, done, info = robust_step(env, action)

            ep_reward += reward
            state = next_state
            steps += 1

        rewards.append(ep_reward)
        if record_q_values:
            q_records.append(np.array(ep_qs))

    mean_r = float(np.mean(rewards))
    std_r = float(np.std(rewards))
    return mean_r, std_r, q_records, rewards

# ---------------------------
# Plot helpers
# ---------------------------
def plot_rewards(dqn_rewards, ddqn_rewards):
    plt.figure(figsize=(10,6))
    plt.plot(dqn_rewards, label='DQN')
    plt.plot(ddqn_rewards, label='Double DQN')
    plt.xlabel("Episode")
    plt.ylabel("Episode return")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("plots/reward_curves.png")
    plt.close()

def plot_q_values_grid(dqn_q_records, ddqn_q_records, n_actions=4):
    def mean_q_over_time(q_records):
        if len(q_records) == 0:
            return np.zeros((1, n_actions), dtype=np.float32)
        max_t = max(r.shape[0] for r in q_records)
        arr = np.full((len(q_records), max_t, n_actions), np.nan, dtype=np.float32)
        for i, r in enumerate(q_records):
            if r.size == 0:
                continue
            arr[i, :r.shape[0], :] = r
        return np.nanmean(arr, axis=0)

    dqn_mean = mean_q_over_time(dqn_q_records)
    ddqn_mean = mean_q_over_time(ddqn_q_records)
    fig, axes = plt.subplots(2,2, figsize=(12,8))
    for a in range(n_actions):
        ax = axes[a//2, a%2]
        t1 = np.arange(dqn_mean.shape[0])
        t2 = np.arange(ddqn_mean.shape[0])
        ax.plot(t1, dqn_mean[:, a], label="DQN")
        ax.plot(t2, ddqn_mean[:, a], label="Double DQN")
        ax.set_title(f"Action {a}")
        ax.set_xlabel("Timestep index (episode-relative)")
        ax.set_ylabel("Q-value")
        ax.legend()
        ax.grid(True)
    plt.tight_layout()
    plt.savefig("plots/q-values-per-action.png")
    plt.close()

# ---------------------------
# Main: train both agents and evaluate
# ---------------------------
def main():
    env = gym.make(ENV_NAME)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    set_seed_env(env, SEED)

    print("Creating agents...")
    dqn = DQNAgent(obs_dim, n_actions, double=False)
    ddqn = DQNAgent(obs_dim, n_actions, double=True)

    per_agent_steps = MAX_TRAIN_STEPS // 2

    print("Training DQN...")
    dqn_rewards, dqn_losses = train(dqn, env, num_steps=per_agent_steps, run_name="dqn")
    print("Training Double DQN...")
    ddqn_rewards, ddqn_losses = train(ddqn, env, num_steps=per_agent_steps, run_name="ddqn")

    # Plot training rewards (per-episode lists)
    plot_rewards(dqn_rewards, ddqn_rewards)

    print("Evaluating DQN...")
    dqn_mean, dqn_std, dqn_q_records, dqn_eval_rewards = evaluate(dqn, env, episodes=100)
    print(f"DQN eval mean={dqn_mean:.2f} std={dqn_std:.2f}")

    print("Evaluating Double DQN...")
    ddqn_mean, ddqn_std, ddqn_q_records, ddqn_eval_rewards = evaluate(ddqn, env, episodes=100)
    print(f"Double DQN eval mean={ddqn_mean:.2f} std={ddqn_std:.2f}")

    results = {
        "dqn": {"mean_return": dqn_mean, "std_return": dqn_std, "all_returns": dqn_eval_rewards},
        "ddqn": {"mean_return": ddqn_mean, "std_return": ddqn_std, "all_returns": ddqn_eval_rewards}
    }
    with open("evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)

    plot_q_values_grid(dqn_q_records, ddqn_q_records, n_actions=n_actions)

    print("All done. Models saved in models/, plots in plots/, evaluation_results.json created.")

if __name__ == "__main__":
    main()
