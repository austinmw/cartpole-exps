"""
CartPole with a simulated slow LLM (100ms delay, always pushes right).
Demonstrates async action loop — env ticks at 50Hz while "LLM" responds slowly.

Usage: python 02_fake_llm.py
"""

import time
import math
import tkinter as tk
import gymnasium as gym
from PIL import Image, ImageTk

TERMINATION_DEG = 40
TIMESTEP = 0.02  # 50Hz
LLM_DELAY = 0.100  # 100ms simulated inference


def fake_llm(obs):
    """Simulated LLM: takes 100ms, always pushes right."""
    time.sleep(LLM_DELAY)
    return 1


def run():
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env.unwrapped.theta_threshold_radians = TERMINATION_DEG * (math.pi / 180)
    obs, info = env.reset()

    frame = env.render()
    h, w = frame.shape[:2]
    SCALE = 2

    root = tk.Tk()
    root.title("CartPole — Fake LLM (100ms, always right)")
    canvas = tk.Canvas(root, width=w * SCALE, height=h * SCALE)
    canvas.pack()
    status = tk.Label(root, text="", font=("Courier", 11), anchor="w")
    status.pack(fill="x", padx=5, pady=2)

    done = False
    step_count = 0
    current_action = 0
    last_llm_time = 0.0
    llm_calls = 0
    t_start = time.monotonic()

    def update():
        nonlocal obs, done, step_count, current_action, last_llm_time, llm_calls

        if done:
            total = time.monotonic() - t_start
            status.config(text=f"DONE — {step_count} steps, {llm_calls} LLM calls, wall={total:.2f}s")
            root.after(4000, root.destroy)
            return

        now = time.monotonic()
        if now - last_llm_time >= LLM_DELAY:
            current_action = fake_llm(obs)
            last_llm_time = time.monotonic()
            llm_calls += 1

        obs, reward, terminated, truncated, info = env.step(current_action)
        done = terminated or truncated
        step_count += 1

        frame = env.render()
        img = Image.fromarray(frame).resize((w * SCALE, h * SCALE), Image.NEAREST)
        photo = ImageTk.PhotoImage(img)
        canvas.create_image(0, 0, anchor=tk.NW, image=photo)
        canvas.image = photo

        angle = math.degrees(obs[2])
        action_str = "RIGHT" if current_action else "LEFT"
        status.config(text=f"Step {step_count} | {action_str} | Angle: {angle:+.1f}° | LLM: {llm_calls}")

        elapsed_ms = int((time.monotonic() - now) * 1000)
        root.after(max(1, int(TIMESTEP * 1000) - elapsed_ms), update)

    root.after(100, update)
    root.mainloop()
    env.close()
    print(f"Episode: {step_count} steps, {llm_calls} LLM calls")


if __name__ == "__main__":
    run()
