
import argparse
import numpy as np
from dino_env import DinoEnv

def run_random(episodes: int, render: bool):
    env = DinoEnv(render_mode="human" if render else None, seed=42)
    total = 0.0
    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        trunc = False
        ep_ret = 0.0
        while not (done or trunc):
            action = np.random.randint(0, 3)  # 0 noop, 1 jump, 2 duck
            obs, r, done, trunc, _ = env.step(int(action))
            ep_ret += r
        total += ep_ret
        print(f"Episode {ep+1}/{episodes} return: {ep_ret:.2f}")
    env.close()
    print(f"Average return: {total / episodes:.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--render", type=lambda s: s.lower() in ["true", "1", "yes"], default=False)
    args = parser.parse_args()
    run_random(args.episodes, args.render)
