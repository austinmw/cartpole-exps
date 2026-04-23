"""
Tiny neural-network baseline for CartPole.

This is the "obvious" non-LLM comparison point:
- 4 input values: [position, velocity, angle, angular_velocity]
- tiny MLP: 4 -> 16 -> 2
- supervised labels from the known good anticipation policy

Usage:
  python 07_small_nn_baseline.py

Notes:
- Requires torch (`uv pip install torch` if missing)
- Trains on CPU by default because the model is tiny and training is fast
- The goal is not novelty — it's to show how absurdly small a standard model can be
  while still solving CartPole, for comparison against the LLM experiments.
"""

import math
import random
import statistics

import gymnasium as gym

try:
    import torch
    import torch.nn as nn
except ImportError as e:
    raise SystemExit(
        "torch is required for 07_small_nn_baseline.py\n"
        "Install with: cd ~/Developer/realtime-cartpole && uv pip install torch"
    ) from e


THRESHOLD_DEG = 40
SEED = 42
TRAIN_EXAMPLES = 50_000
EPOCHS = 20
BATCH_SIZE = 512
LR = 1e-3
EVAL_RUNS = 10


def optimal_action(state):
    """Hand-coded anticipation policy used only to generate labels."""
    _, _, angle, ang_vel = state
    return 1 if (angle + 0.5 * ang_vel) > 0 else 0


def generate_dataset(n=TRAIN_EXAMPLES):
    """Generate synthetic CartPole states + optimal labels."""
    xs, ys = [], []
    for _ in range(n):
        pos = max(-2.4, min(2.4, random.gauss(0, 0.5)))
        vel = max(-3.0, min(3.0, random.gauss(0, 0.5)))

        if random.random() < 0.7:
            angle = random.gauss(0, 0.05)
            ang_vel = random.gauss(0, 0.3)
        else:
            angle = random.gauss(0, 0.3)
            ang_vel = random.gauss(0, 1.5)

        angle = max(-0.7, min(0.7, angle))
        ang_vel = max(-3.0, min(3.0, ang_vel))

        state = [pos, vel, angle, ang_vel]
        xs.append(state)
        ys.append(optimal_action(state))

    x = torch.tensor(xs, dtype=torch.float32)
    y = torch.tensor(ys, dtype=torch.long)
    return x, y


class TinyCartPoleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 16),
            nn.Tanh(),
            nn.Linear(16, 2),
        )

    def forward(self, x):
        return self.net(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def train():
    random.seed(SEED)
    torch.manual_seed(SEED)

    print("Generating dataset...")
    x, y = generate_dataset()
    print(f"  examples: {len(x):,}")
    print(f"  action 0: {(y == 0).sum().item():,}")
    print(f"  action 1: {(y == 1).sum().item():,}")

    model = TinyCartPoleMLP()
    print(f"\nModel: 4 -> 16 -> 2")
    print(f"Trainable parameters: {count_params(model):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    print("\nTraining...")
    for epoch in range(EPOCHS):
        perm = torch.randperm(len(x))
        x_shuf = x[perm]
        y_shuf = y[perm]

        epoch_loss = 0.0
        for i in range(0, len(x_shuf), BATCH_SIZE):
            xb = x_shuf[i : i + BATCH_SIZE]
            yb = y_shuf[i : i + BATCH_SIZE]

            logits = model(xb)
            loss = loss_fn(logits, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(xb)

        epoch_loss /= len(x)
        if epoch % 5 == 0 or epoch == EPOCHS - 1:
            with torch.no_grad():
                preds = model(x).argmax(dim=-1)
                acc = (preds == y).float().mean().item()
            print(f"  epoch {epoch+1:>2}: loss={epoch_loss:.4f} acc={acc*100:.2f}%")

    return model


def run_episode(model):
    env = gym.make("CartPole-v1")
    env.unwrapped.theta_threshold_radians = THRESHOLD_DEG * (math.pi / 180)
    obs, _ = env.reset()

    done = False
    steps = 0
    while not done:
        x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            action = int(model(x).argmax(dim=-1).item())
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        steps += 1
        if steps >= 500:
            break

    env.close()
    return steps


def evaluate(model):
    print("\nEvaluating on CartPole...")
    results = []
    for i in range(EVAL_RUNS):
        steps = run_episode(model)
        results.append(steps)
        suffix = "  <- PERFECT" if steps >= 500 else ""
        print(f"  Run {i+1:>2}: {steps}{suffix}")

    print("\nSummary")
    print(f"  Mean:    {statistics.mean(results):.0f}")
    print(f"  Median:  {statistics.median(results):.0f}")
    print(f"  Min/Max: {min(results)} / {max(results)}")
    print(f"  Perfect: {sum(1 for r in results if r >= 500)}/{EVAL_RUNS}")


if __name__ == "__main__":
    model = train()
    evaluate(model)
