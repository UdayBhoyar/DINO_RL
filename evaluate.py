
import argparse
import os
import torch
import numpy as np
from dino_env import DinoEnv
from train_dqn import QNetwork

def evaluate(model_path: str, episodes: int, render: bool, seed: int = 123):
    env = DinoEnv(render_mode="human" if render else None, seed=seed)
    obs, _ = env.reset(seed=seed)
    obs_dim = obs.shape[0]
    act_dim = 3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy_net = QNetwork(obs_dim, act_dim).to(device)
    policy_net.load_state_dict(torch.load(model_path, map_location=device))
    policy_net.eval()

    total = 0.0
    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        trunc = False
        ep_ret = 0.0
        while not (done or trunc):
            with torch.no_grad():
                qvals = policy_net(torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
                action = int(torch.argmax(qvals, dim=1).item())
            obs, r, done, trunc, _ = env.step(action)
            ep_ret += r
        print(f"Episode {ep+1}/{episodes} return: {ep_ret:.2f}")
        total += ep_ret
    env.close()
    print(f"Average return over {episodes} episodes: {total / episodes:.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="models/dqn_dino.pth")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--render", type=lambda s: s.lower() in ['true','1','yes'], default=True)
    args = parser.parse_args()
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
    evaluate(args.model_path, args.episodes, args.render)
