"""
CartPole rule-based baselines for comparison.

- simple:     if angle > 0 push right, else left
- anticipate: if (angle + 0.5 * angular_velocity) > 0 push right

Usage:
  python 03_baselines.py simple
  python 03_baselines.py anticipate
"""

import sys
import time
import math
import tkinter as tk
import gymnasium as gym
from PIL import Image, ImageTk

TERMINATION_DEG = 40
TIMESTEP = 0.02  # 50Hz


def policy_simple(obs):
    """React to current angle only."""
    return 1 if obs[2] > 0 else 0


def policy_anticipate(obs):
    """Anticipate momentum: angle + velocity lookahead."""
    return 1 if (obs[2] + 0.5 * obs[3]) > 0 else 0


POLICIES = {
    "simple": ("if angle > 0 push right, else left", policy_simple),
    "anticipate": ("if (angle + 0.5 * ang_vel) > 0 push right", policy_anticipate),
}


def run(policy_name):
    label, policy_fn = POLICIES[policy_name]
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env.unwrapped.theta_threshold_radians = TERMINATION_DEG * (math.pi / 180)
    obs, _ = env.reset()

    frame = env.render()
    h, w = frame.shape[:2]
    SCALE = 2

    root = tk.Tk()
    root.title(f"CartPole — {policy_name} baseline")
    canvas = tk.Canvas(root, width=w * SCALE, height=h * SCALE)
    canvas.pack()
    info_label = tk.Label(root, text=label, font=("Courier", 11), anchor="w")
    info_label.pack(fill="x", padx=5, pady=2)
    status = tk.Label(root, text="", font=("Courier", 11), anchor="w")
    status.pack(fill="x", padx=5, pady=2)

    done = False
    step_count = 0
    t_start = time.monotonic()

    def update():
        nonlocal obs, done, step_count

        if done:
            total = time.monotonic() - t_start
            result = "SOLVED ✓" if step_count >= 500 else "FAILED ✗"
            status.config(text=f"DONE — {step_count}/500 steps | {result} | wall={total:.1f}s")
            root.after(5000, root.destroy)
            return

        t_step = time.monotonic()
        action = policy_fn(obs)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        step_count += 1

        frame = env.render()
        img = Image.fromarray(frame).resize((w * SCALE, h * SCALE), Image.NEAREST)
        photo = ImageTk.PhotoImage(img)
        canvas.create_image(0, 0, anchor=tk.NW, image=photo)
        canvas.image = photo

        angle = math.degrees(obs[2])
        action_str = "RIGHT" if action else "LEFT"
        status.config(text=f"Step {step_count} | {action_str} | Angle: {angle:+.1f}°")

        elapsed_ms = int((time.monotonic() - t_step) * 1000)
        root.after(max(1, int(TIMESTEP * 1000) - elapsed_ms), update)

    root.after(100, update)
    root.mainloop()
    env.close()

    result = "SOLVED" if step_count >= 500 else "FAILED"
    print(f"Baseline '{policy_name}': {step_count}/500 steps — {result}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in POLICIES:
        print(f"Usage: python {sys.argv[0]} [simple|anticipate]")
        sys.exit(1)
    run(sys.argv[1])
