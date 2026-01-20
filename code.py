"""
Self-Evolving AI Cyber Defender
Single-file runnable project (demo)

Features:
- Simulated host environment (attacks, CPU/network/process metrics)
- Q-learning agent (tabular) with save/load Q-table
- Optional DQN (PyTorch) if torch is instalpython self_evolving_defender.py --episodes 50led
- Training loop, evaluation, and plotting of reward curve

How to run:
- Recommended: create a virtualenv, install requirements in requirements.txt
- requirements (optional): numpy, matplotlib, torch (if using dqn)

Example:
    python self_evolving_defender.py --episodes 500 --mode qlearning --save /tmp/qtable.json
    python self_evolving_defender.py --episodes 300 --mode dqn    # requires torchpython self_evolving_defender.py --episodes 10 --render --eval


This file is intentionally self-contained for experimentation and learning.

"""

import argparse
import json
import os
import random
import time
from collections import defaultdict, deque

import numpy as np # pyright: ignore[reportMissingImports]

# Optional plotting
try:
    import matplotlib.pyplot as plt # pyright: ignore[reportMissingModuleSource]
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False

# Optional PyTorch DQN
try:
    import torch # pyright: ignore[reportMissingImports]
    import torch.nn as nn # pyright: ignore[reportMissingImports]
    import torch.optim as optim # pyright: ignore[reportMissingImports]
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


# ---------------------- Environment ----------------------
class SimpleHostEnv:
    """Tiny simulated host environment for demo purposes.

    State (discrete tuple):
      - host_threat: 0..4 (internal detection metric)
      - cpu_load: 0..4=
      - net_anom: 0..4

    Actions:
      0 - do_nothing
      1 - block_ip
      2 - kill_proc
      3 - isolate_port

    Episode ends after `max_steps` or threat >= 4 (failure)
    """
    def __init__(self, seed=None, max_steps=20):
        self.rng = random.Random(seed)
        self.max_steps = max_steps
        self.state = None
        self.step_count = 0

    def reset(self):
        self.state = [self.rng.randint(0,1), self.rng.randint(0,1), self.rng.randint(0,1)]
        self.step_count = 0
        return tuple(self.state)

    def simulate_attack_event(self):
        p = self.rng.random()
        if p < 0.45:
            idx = self.rng.choice([1,2])  # cpu or net
            self.state[idx] = min(4, self.state[idx] + 1)
        elif p < 0.75:
            idx = self.rng.choice([0,1,2])
            self.state[idx] = min(4, self.state[idx] + 2)
        else:
            self.state[0] = min(4, self.state[0] + 2)
            self.state[1] = min(4, self.state[1] + 1)
            self.state[2] = min(4, self.state[2] + 1)

    def compute_threat_level(self):
        # combine metrics into coarse threat 0..4
        threat = min(4, int(round(0.6*self.state[0] + 0.2*self.state[1] + 0.2*self.state[2])))
        return threat

    def step(self, action):
        self.step_count += 1
        # attack occurs with probability
        if self.rng.random() < 0.7:
            self.simulate_attack_event()

        prev_threat = self.compute_threat_level()

        # apply action effects
        if action == 1:  # block_ip
            self.state[2] = max(0, self.state[2] - 2)
            if self.rng.random() < 0.1:
                self.state[1] = min(4, self.state[1] + 1)
        elif action == 2:  # kill_proc
            self.state[1] = max(0, self.state[1] - 2)
            if self.rng.random() < 0.05:
                self.state[0] = min(4, self.state[0] + 1)
        elif action == 3:  # isolate_port
            self.state[2] = max(0, self.state[2] - 1)
            self.state[1] = max(0, self.state[1] - 1)
        elif action == 0:
            pass
        else:
            raise ValueError("Invalid action")

        new_threat = self.compute_threat_level()

        reward = (prev_threat - new_threat) * 2.0
        action_cost = 0.0 if action==0 else -0.2
        if action == 3:
            action_cost -= 0.05
        reward += action_cost

        done = False
        if new_threat >= 4:
            done = True
            reward -= 3.0
        if self.step_count >= self.max_steps:
            done = True

        return tuple(self.state), reward, done, {'threat': new_threat}

    def render(self):
        print(f"State(threat,cpu,net) = {tuple(self.state)} -> threat={self.compute_threat_level()}")


# ---------------------- Q-Learning Agent ----------------------
class QLearner:
    def __init__(self, n_actions=4, alpha=0.6, gamma=0.95, epsilon=0.25, seed=None):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q = defaultdict(float)
        self.rng = random.Random(seed)

    def get_q(self, state, action):
        return self.q[(state, action)]

    def choose_action(self, state):
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(self.n_actions)
        else:
            qvals = [self.get_q(state,a) for a in range(self.n_actions)]
            maxq = max(qvals)
            choices = [i for i,v in enumerate(qvals) if v==maxq]
            return self.rng.choice(choices)

    def update(self, state, action, reward, next_state, done):
        cur = self.get_q(state, action)
        if done:
            target = reward
        else:
            next_qs = [self.get_q(next_state,a) for a in range(self.n_actions)]
            target = reward + self.gamma * max(next_qs)
        self.q[(state, action)] = cur + self.alpha * (target - cur)

    def save(self, path):
        dump = {f"{state}|{action}": float(v) for (state,action), v in self.q.items()}
        with open(path, 'w') as f:
            json.dump(dump, f, indent=2)

    def load(self, path):
        with open(path,'r') as f:
            data = json.load(f)
        for key, val in data.items():
            st, act = key.split('|')
            # eval state tuple safely
            state = tuple(int(x) for x in st.strip('()').split(',')) if st.strip() else ()
            self.q[(state,int(act))] = float(val)


# ---------------------- Optional DQN (if torch present) ----------------------
if HAS_TORCH:
    class ReplayBuffer:
        def __init__(self, capacity=10000):
            self.buf = deque(maxlen=capacity)

        def add(self, s,a,r,ns,d):
            self.buf.append((s,a,r,ns,d))

        def sample(self,batch_size=64):
            idx = np.random.choice(len(self.buf), size=batch_size, replace=False)
            s,a,r,ns,d = zip(*[self.buf[i] for i in idx])
            return np.array(s), np.array(a), np.array(r), np.array(ns), np.array(d)

        def __len__(self):
            return len(self.buf)

    class DQN(nn.Module):
        def __init__(self, state_dim=3, n_actions=4):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, n_actions)
            )

        def forward(self, x):
            return self.net(x.float())

    class DQNAgent:
        def __init__(self, n_actions=4, lr=1e-3, gamma=0.99, epsilon=0.3, device=None):
            self.n_actions = n_actions
            self.gamma = gamma
            self.epsilon = epsilon
            self.device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
            self.net = DQN(state_dim=3, n_actions=n_actions).to(self.device)
            self.tgt = DQN(state_dim=3, n_actions=n_actions).to(self.device)
            self.tgt.load_state_dict(self.net.state_dict())
            self.optim = optim.Adam(self.net.parameters(), lr=lr)
            self.replay = ReplayBuffer(20000)
            self.steps = 0

        def choose_action(self, state):
            if random.random() < self.epsilon:
                return random.randrange(self.n_actions)
            with torch.no_grad():
                s = torch.tensor(state, device=self.device).float().unsqueeze(0)
                q = self.net(s)
                return int(q.argmax().item())

        def update(self, batch_size=64):
            if len(self.replay) < batch_size:
                return
            s,a,r,ns,d = self.replay.sample(batch_size)
            s = torch.tensor(s, device=self.device).float()
            ns = torch.tensor(ns, device=self.device).float()
            a = torch.tensor(a, device=self.device).long()
            r = torch.tensor(r, device=self.device).float()
            d = torch.tensor(d, device=self.device).float()

            q = self.net(s)
            q = q.gather(1, a.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                next_q = self.tgt(ns).max(1)[0]
                target = r + (1.0 - d) * self.gamma * next_q

            loss = nn.functional.mse_loss(q, target)
            self.optim.zero_grad()
            loss.backward()
            self.optim.step()

            self.steps += 1
            if self.steps % 200 == 0:
                self.tgt.load_state_dict(self.net.state_dict())

        def save(self, path):
            torch.save(self.net.state_dict(), path)

        def load(self, path):
            self.net.load_state_dict(torch.load(path))
            self.tgt.load_state_dict(self.net.state_dict())


# ---------------------- Training Loop ----------------------
def train_qlearning(episodes=500, seed=0, render=False, save_path=None):
    env = SimpleHostEnv(seed=seed)
    agent = QLearner(alpha=0.6, gamma=0.95, epsilon=0.25, seed=seed)
    rewards = []
    successes = 0

    for ep in range(1, episodes+1):
        s = env.reset()
        total = 0.0
        done = False
        while not done:
            a = agent.choose_action(s)
            ns, r, done, info = env.step(a)
            agent.update(s, a, r, ns, done)
            s = ns
            total += r
        rewards.append(total)
        if info.get('threat',0) < 4:
            successes += 1
        # decay epsilon
        if agent.epsilon > 0.02:
            agent.epsilon *= 0.995
        if ep % max(1, episodes//10) == 0 or ep==1:
            avg = np.mean(rewards[-min(25,len(rewards)):])
            print(f"Episode {ep}/{episodes} | avg_reward(last25)={avg:.2f} | successes={successes}/{ep} | eps={agent.epsilon:.3f}")

    if save_path:
        agent.save(save_path)
        print(f"Saved Q-table to {save_path}")
    return env, agent, rewards


def train_dqn(episodes=500, seed=0, render=False, save_path=None):
    if not HAS_TORCH:
        raise RuntimeError('PyTorch not available. Install torch to use DQN mode.')
    env = SimpleHostEnv(seed=seed)
    agent = DQNAgent(n_actions=4, epsilon=0.4)
    rewards = []

    for ep in range(1, episodes+1):
        s = env.reset()
        total = 0.0
        done = False
        while not done:
            a = agent.choose_action(s)
            ns, r, done, info = env.step(a)
            agent.replay.add(s,a,r,ns,1.0 if done else 0.0)
            agent.update(batch_size=64)
            s = ns
            total += r
        rewards.append(total)
        # epsilon decay
        if agent.epsilon > 0.02:
            agent.epsilon *= 0.995
        if ep % max(1, episodes//10) == 0 or ep==1:
            avg = np.mean(rewards[-min(25,len(rewards)):])
            print(f"[DQN] Episode {ep}/{episodes} | avg_reward(last25)={avg:.2f} | eps={agent.epsilon:.3f}")

    if save_path:
        agent.save(save_path)
        print(f"Saved DQN model to {save_path}")
    return env, agent, rewards


# ---------------------- Evaluation & Utilities ----------------------

def evaluate_agent(env, agent, episodes=5, render=True):
    agent_eps = getattr(agent, 'epsilon', None)
    if hasattr(agent, 'epsilon'):
        agent.epsilon = 0.0
    results = []
    for ep in range(episodes):
        s = env.reset()
        done = False
        total = 0.0
        steps = 0
        if render:
            env.render()
        while not done:
            a = agent.choose_action(s)
            s, r, done, info = env.step(a)
            total += r
            steps += 1
            if render:
                env.render()
                time.sleep(0.05)
        results.append((total, info.get('threat', None), steps))
        if render:
            print(f"Eval ep {ep+1}: total={total:.2f}, final_threat={info.get('threat')}, steps={steps}\n")
    if agent_eps is not None:
        agent.epsilon = agent_eps
    return results


def plot_rewards(rewards, title='Rewards'):
    if not HAS_MATPLOTLIB:
        print('matplotlib not available; skipping plot')
        return
    plt.figure(figsize=(8,4))
    plt.plot(rewards, label='episodic reward')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ---------------------- CLI ----------------------
def main():
    p = argparse.ArgumentParser(description='Self-Evolving AI Cyber Defender (demo)')
    p.add_argument('--mode', choices=['qlearning','dqn'], default='qlearning')
    p.add_argument('--episodes', type=int, default=300)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--save', type=str, default=None)
    p.add_argument('--eval', action='store_true')
    p.add_argument('--plot', action='store_true')
    p.add_argument('--render', action='store_true')
    args = p.parse_args()

    if args.mode == 'qlearning':
        env, agent, rewards = train_qlearning(episodes=args.episodes, seed=args.seed, save_path=args.save, render=args.render)
    else:
        env, agent, rewards = train_dqn(episodes=args.episodes, seed=args.seed, save_path=args.save, render=args.render)

    if args.plot:
        plot_rewards(rewards, title=f'{args.mode} rewards')

    if args.eval:
        print('\nRunning evaluation episodes...')
        evaluate_agent(env, agent, episodes=5, render=args.render)

    print('\nDone')


if __name__ == '__main__':
    main()
