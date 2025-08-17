
# Dino-RL — Reinforcement Learning Agent for a Chrome Dino–style Game

This project implements a lightweight Chrome Dino–style runner using `pygame` and
a Deep Q-Network (DQN) agent in PyTorch that learns to jump/duck to avoid obstacles.

## Features
- Minimal, **feature-based** state (no raw pixels) for fast learning
- Standard Gymnasium-like API (`reset`, `step`, `render`, `seed`)
- Clean DQN implementation (replay buffer, target network, epsilon-greedy)
- Works headless or with a simple Pygame renderer

## Project Structure
```
dino-rl/
├── dino_env.py           # Pygame-based Dino environment (Gymnasium-style)
├── train_dqn.py          # DQN training script
├── random_agent.py       # Sanity-check runner (random policy)
├── evaluate.py           # Run a saved DQN model for a few episodes
├── models/               # Saved models (created at runtime)
└── README.md
```

## Installation
```bash
# Create a virtual environment (recommended)
python -m venv .venv && source .venv/bin/activate   # (Linux/Mac)
# On Windows (PowerShell):
# python -m venv .venv; .\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install pygame gymnasium numpy torch
```

> PyTorch install can vary by OS/GPU; see https://pytorch.org/get-started/locally/ if needed.

## Quickstart
1) **Smoke test (random policy):**
```bash
python random_agent.py --episodes 3 --render false
```

2) **Train DQN:**
```bash
python train_dqn.py --episodes 300 --render false
```
(You can set `--render true` to visualize but training will be slower.)

3) **Evaluate a trained model:**
```bash
python evaluate.py --model_path models/dqn_dino.pth --episodes 5 --render true
```

## Observation & Action Space
- **Observation (6 floats):**
  1. `dist_next` — normalized distance to next obstacle [0, 1]
  2. `obs_width` — normalized width of next obstacle [0, 1]
  3. `obs_height` — normalized height of next obstacle [0, 1]
  4. `dino_y` — normalized vertical position of the dino [0, 1]
  5. `dino_vy` — normalized vertical velocity [−1, 1]
  6. `speed` — normalized game speed [0, 1]

- **Actions (Discrete 3):**
  - `0`: No-op (keep running)
  - `1`: Jump
  - `2`: Duck

## Reward Design
- `+0.1` per time step survived
- `+1.0` for successfully passing an obstacle
- `−10.0` on collision (episode ends)

## Tips
- Training speed depends on CPU/GPU and chosen render mode.
- If learning is unstable, tune: learning rate, epsilon schedule, network size, reward scale, and max episode steps.
