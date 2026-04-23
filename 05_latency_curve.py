"""
Latency vs Survival curve for CartPole.

Runs the optimal anticipation policy with artificial inference delays from
0ms to 500ms. Shows the critical latency threshold for real-time control.

Usage: python 05_latency_curve.py [episodes_per_delay]
"""

import sys
import math
import statistics
import gymnasium as gym

TERMINATION_DEG = 40
TIMESTEP = 0.02  # 50Hz


def policy_anticipate(obs):
    return 1 if (obs[2] + 0.5 * obs[3]) > 0 else 0


def run_episode(delay_ms):
    """Run one episode with simulated inference delay. Returns steps survived."""
    env = gym.make("CartPole-v1")
    env.unwrapped.theta_threshold_radians = TERMINATION_DEG * (math.pi / 180)
    obs, _ = env.reset()

    steps_per_action = max(1, round(delay_ms / (TIMESTEP * 1000)))
    done = False
    step_count = 0
    current_action = 0

    while not done:
        if step_count % steps_per_action == 0:
            current_action = policy_anticipate(obs)
        obs, _, terminated, truncated, _ = env.step(current_action)
        done = terminated or truncated
        step_count += 1

    env.close()
    return step_count


def main(episodes=20):
    delays = [0, 5, 10, 15, 20, 30, 50, 75, 100, 125, 150, 175, 200, 250, 300, 400, 500]

    print("=" * 85)
    print(f"LATENCY vs SURVIVAL — CartPole ({TERMINATION_DEG}° threshold, {episodes} episodes/delay)")
    print("=" * 85)
    print()
    print(f"{'Delay':>7} {'Steps/':>7} {'Median':>7} {'Min':>5} {'Max':>5} {'Solve%':>7}  Bar")
    print(f"{'(ms)':>7} {'action':>7} {'steps':>7} {'':>5} {'':>5} {'':>7}")
    print("─" * 85)

    for delay in delays:
        steps_per_action = max(1, round(delay / 20))
        results = [run_episode(delay) for _ in range(episodes)]

        med = statistics.median(results)
        mn, mx = min(results), max(results)
        solve_pct = sum(1 for s in results if s >= 500) / episodes * 100
        bar = "█" * int(med / 10)

        # Reference markers
        marker = ""
        if delay == 0:    marker = " ← instant (ceiling)"
        elif delay == 15: marker = " ← DGX Spark local (MoE)"
        elif delay == 20: marker = " ← DGX Spark local (4B)"
        elif delay == 125: marker = " ← Groq API (best case)"
        elif delay == 175: marker = " ← Groq API (median)"

        print(f"{delay:>6}ms {steps_per_action:>6}x {med:>7.0f} {mn:>5} {mx:>5} "
              f"{solve_pct:>6.0f}%  {bar}{marker}")

    print()
    print("DGX Spark local (~15-20ms):  Should solve reliably")
    print("Groq API (~130-175ms):       Marginal — pole barely controllable")
    print("Other APIs (300ms+):         Unplayable")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    main(episodes=n)
