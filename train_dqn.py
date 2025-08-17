
import argparse
import os
import random
from collections import deque, namedtuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from dino_env import DinoEnv

Transition = namedtuple("Transition", ["state", "action", "reward", "next_state", "done"])

class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, act_dim),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.obs_dim = obs_dim

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states = torch.tensor(np.array([t.state for t in batch]), dtype=torch.float32)
        actions = torch.tensor([t.action for t in batch], dtype=torch.long).unsqueeze(1)
        rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32).unsqueeze(1)
        next_states = torch.tensor(np.array([t.next_state for t in batch]), dtype=torch.float32)
        dones = torch.tensor([t.done for t in batch], dtype=torch.float32).unsqueeze(1)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = DinoEnv(render_mode="human" if args.render else None, seed=args.seed)
    obs, _ = env.reset(seed=args.seed)
    obs_dim = obs.shape[0]
    act_dim = 3

    policy_net = QNetwork(obs_dim, act_dim).to(device)
    target_net = QNetwork(obs_dim, act_dim).to(device)
    target_net.load_state_dict(policy_net.state_dict())

    optimizer = optim.AdamW(policy_net.parameters(), lr=args.lr)
    criterion = nn.SmoothL1Loss()

    buffer = ReplayBuffer(args.replay_size, obs_dim)

    eps_start = args.eps_start
    eps_end = args.eps_end
    eps_decay_steps = args.eps_decay_steps
    global_step = 0

    def epsilon():
        return max(eps_end, eps_start - (eps_start - eps_end) * (global_step / eps_decay_steps))

    best_return = -1e9
    for ep in range(1, args.episodes + 1):
        obs, _ = env.reset()
        done = False
        trunc = False
        ep_ret = 0.0
        ep_len = 0

        while not (done or trunc):
            global_step += 1
            ep_len += 1

            # Epsilon-greedy action selection
            if random.random() < epsilon():
                action = random.randrange(act_dim)
            else:
                with torch.no_grad():
                    qvals = policy_net(torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
                    action = int(torch.argmax(qvals, dim=1).item())

            next_obs, reward, done, trunc, _ = env.step(action)
            buffer.push(obs, action, reward, next_obs, float(done or trunc))
            obs = next_obs
            ep_ret += reward

            # Learning step
            if len(buffer) >= args.learn_start and global_step % args.train_every == 0:
                states, actions, rewards, next_states, dones = buffer.sample(args.batch_size)
                states = states.to(device)
                actions = actions.to(device)
                rewards = rewards.to(device)
                next_states = next_states.to(device)
                dones = dones.to(device)

                # Q(s,a)
                q_values = policy_net(states).gather(1, actions)

                # Target: r + gamma * max_a' Q_target(s',a') * (1 - done)
                with torch.no_grad():
                    next_q = target_net(next_states).max(1, keepdim=True)[0]
                    target = rewards + args.gamma * next_q * (1.0 - dones)

                loss = criterion(q_values, target)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=10.0)
                optimizer.step()

            # Target network update
            if global_step % args.target_update == 0:
                target_net.load_state_dict(policy_net.state_dict())

        # End of episode logging
        print(f"Episode {ep}/{args.episodes}  Return: {ep_ret:.2f}  Steps: {ep_len}  Eps: {epsilon():.3f}  Buffer: {len(buffer)}")

        # Save best model
        if ep_ret > best_return:
            best_return = ep_ret
            os.makedirs("models", exist_ok=True)
            torch.save(policy_net.state_dict(), os.path.join("models", "dqn_dino.pth"))

    env.close()
    print("Training done. Best return:", best_return)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--render", type=lambda s: s.lower() in ["true", "1", "yes"], default=False)
    parser.add_argument("--seed", type=int, default=42)

    # DQN hyperparameters
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--replay_size", type=int, default=50000)
    parser.add_argument("--learn_start", type=int, default=1000)
    parser.add_argument("--train_every", type=int, default=4)
    parser.add_argument("--target_update", type=int, default=1000)

    # Exploration
    parser.add_argument("--eps_start", type=float, default=1.0)
    parser.add_argument("--eps_end", type=float, default=0.05)
    parser.add_argument("--eps_decay_steps", type=int, default=100000)

    args = parser.parse_args()
    train(args)
