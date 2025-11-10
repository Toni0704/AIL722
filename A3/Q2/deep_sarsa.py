import os
import json
import random
from collections import deque, namedtuple

import gymnasium as gym
import imageio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
import copy

# ----------------------------
# Hyperparameters & paths
# ----------------------------
lr = 1e-4
gamma = 0.99

eps_start = 1.0
eps_end = 0.01
eps_decay = 0.999  # decay slowly so agent explores longer

batch_size = 64
target_sync_every = 10  # episodes
num_episodes = 5000
max_buffer = 10_000
seed = 42

models_dir = "human/models"
eval_dir = "human/evaluation"
gifs_dir = "human/gifs"
best_model_file = os.path.join(models_dir, "best_deep_sarsa.pt")
eval_json_file = os.path.join(eval_dir, "lunarlander_evaluation_results.json")
gif_file = os.path.join(gifs_dir, "lunarlander.gif")

# Sarsa stores (s, a, r, s', a', done)
Experience = namedtuple("Experience", ("state", "action", "reward", "next_state", "next_action", "done"))


def set_seed(s):
    """Make runs repeatable-ish."""
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    # MPS guard (Apple silicon); ok if not available
    try:
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(s)
            print("Using MPS backend")
    except Exception:
        pass
    # reduce nondeterminism (may slow down)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Seed -> {s}")


class QNet(nn.Module):
    """Simple MLP for Q(s,·). Kept intentionally straightforward."""
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.out = nn.Linear(256, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)


class ReplayBuffer:
    """Tiny on-policy buffer — we collect an episode's worth then train and discard."""
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)

    def push(self, *args):
        self.buf.append(Experience(*args))

    def sample(self, n):
        return random.sample(self.buf, n)

    def get_all(self):
        return list(self.buf)

    def clear(self):
        self.buf.clear()

    def __len__(self):
        return len(self.buf)


class DeepSarsaAgent:
    def __init__(self):
        self.env = gym.make("LunarLander-v3")
        self.s_dim = self.env.observation_space.shape[0]
        self.a_dim = self.env.action_space.n

        # networks
        self.policy = QNet(self.s_dim, self.a_dim)
        self.target = QNet(self.s_dim, self.a_dim)
        self.target.load_state_dict(self.policy.state_dict())
        self.target.eval()

        self.optim = optim.Adam(self.policy.parameters(), lr=lr)

        self.buffer = ReplayBuffer(max_buffer)
        self.epsilon = eps_start
        self.best_eval = -float("inf")

    def act(self, state, eval_mode=False):
        """Epsilon-greedy action selection."""
        st = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        if eval_mode or random.random() > self.epsilon:
            with torch.no_grad():
                q = self.policy(st)
                return int(q.argmax().item())
        return int(self.env.action_space.sample())

    def optimize(self):
        """Single batch SARSA update (uses target network for stability)."""
        if len(self.buffer) < batch_size:
            return

        experiences = self.buffer.sample(batch_size)
        batch = Experience(*zip(*experiences))

        states = torch.tensor(np.array(batch.state), dtype=torch.float32)
        actions = torch.tensor(batch.action, dtype=torch.long).unsqueeze(1)
        rewards = torch.tensor(batch.reward, dtype=torch.float32).unsqueeze(1)
        next_states = torch.tensor(np.array(batch.next_state), dtype=torch.float32)
        next_actions = torch.tensor(batch.next_action, dtype=torch.long).unsqueeze(1)
        dones = torch.tensor(batch.done, dtype=torch.float32).unsqueeze(1)

        with torch.no_grad():
            q_next = self.target(next_states).gather(1, next_actions)

        y = rewards + gamma * q_next * (1.0 - dones)
        q_sa = self.policy(states).gather(1, actions)

        loss = F.smooth_l1_loss(q_sa, y)

        self.optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.optim.step()

    def train(self):
        print("=== Training started ===")
        recent_rewards = deque(maxlen=100)
        progress = tqdm(range(num_episodes), desc="Train", unit="ep")

        for ep in progress:
            # reset environment with per-episode seed for reproducibility
            state, _ = self.env.reset(seed=seed + ep)
            action = self.act(state)
            ep_reward = 0.0

            done = False
            while not done:
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                next_action = self.act(next_state)  # SARSA: choose a' from s'
                done = terminated or truncated

                self.buffer.push(state, action, reward, next_state, next_action, done)
                ep_reward += reward

                state = next_state
                action = next_action

            recent_rewards.append(ep_reward)

            # do a bunch of gradient steps on the collected on-policy data
            if len(self.buffer) > batch_size:
                for _ in range(50):
                    self.optimize()

            # periodic evaluation & saving
            if (ep + 1) % 10 == 0:
                mean_eval = self.evaluate(num_episodes=10)
                if mean_eval > self.best_eval:
                    self.best_eval = mean_eval
                    torch.save(self.policy.state_dict(), best_model_file)
                    tqdm.write(f"*** New best model saved (eval reward {mean_eval:.2f})")

            # drop everything — on-policy semantics
            self.buffer.clear()

            # sync target network sometimes
            if (ep + 1) % target_sync_every == 0:
                self.target.load_state_dict(self.policy.state_dict())

            # decay epsilon
            self.epsilon = max(eps_end, self.epsilon * eps_decay)

            avg100 = float(np.mean(recent_rewards)) if recent_rewards else 0.0
            progress.set_postfix({
                "EpReward": f"{ep_reward:.1f}",
                "Avg100": f"{avg100:.1f}",
                "eps": f"{self.epsilon:.3f}",
                "Buf": len(self.buffer)
            })

        progress.close()
        print("=== Training finished ===")
        self.env.close()

    def evaluate(self, num_episodes=10):
        """Run deterministic episodes (no epsilon exploration)."""
        ev = gym.make("LunarLander-v3")
        rewards = []
        for i in range(num_episodes):
            state, _ = ev.reset(seed=seed + 10000 + i)
            total = 0.0
            done = False
            while not done:
                action = self.act(state, eval_mode=True)
                state, reward, terminated, truncated, _ = ev.step(action)
                total += reward
                done = terminated or truncated
            rewards.append(total)
        ev.close()
        return float(np.mean(rewards))

    def final_evaluation_and_save(self):
        """Run final 100 episodes using the best saved model and write JSON results."""
        print("\n--- Final evaluation (100 episodes) ---")
        ev = gym.make("LunarLander-v3")

        model = QNet(self.s_dim, self.a_dim)
        model.load_state_dict(torch.load(best_model_file))
        model.eval()

        rewards = []
        for i in range(100):
            state, _ = ev.reset(seed=seed + 20000 + i)
            total = 0.0
            done = False
            while not done:
                with torch.no_grad():
                    st = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                    action = int(model(st).argmax().item())
                state, reward, terminated, truncated, _ = ev.step(action)
                total += reward
                done = terminated or truncated
            rewards.append(total)
            if (i + 1) % 20 == 0:
                print(f"Completed {i+1}/100")

        ev.close()
        mean_r = float(np.mean(rewards))
        std_r = float(np.std(rewards))
        print(f"Final eval -> mean: {mean_r:.2f}, std: {std_r:.2f}")

        os.makedirs(eval_dir, exist_ok=True)
        with open(eval_json_file, "w") as f:
            json.dump({"mean_reward": mean_r, "std_reward": std_r}, f, indent=4)
        print(f"Saved eval results to {eval_json_file}")

    def make_gif(self):
        """Render one episode from the best model and save a GIF."""
        print("\n--- Making GIF ---")
        env = gym.make("LunarLander-v3", render_mode="rgb_array")
        model = QNet(self.s_dim, self.a_dim)
        model.load_state_dict(torch.load(best_model_file))
        model.eval()

        frames = []
        state, _ = env.reset(seed=seed + 30000)
        done = False
        while not done:
            frames.append(env.render())
            with torch.no_grad():
                st = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                action = int(model(st).argmax().item())
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

        env.close()
        os.makedirs(gifs_dir, exist_ok=True)
        imageio.mimsave(gif_file, frames, fps=30)
        print(f"Saved GIF to {gif_file}")


def main():
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(gifs_dir, exist_ok=True)

    set_seed(seed)
    agent = DeepSarsaAgent()
    agent.train()
    agent.final_evaluation_and_save()
    agent.make_gif()
    print("\nAll done.")


if __name__ == "__main__":
    main()
