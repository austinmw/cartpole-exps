"""
CartPole with no agent — pole just falls under gravity.
Verifies the real-time environment is working.

Usage: python 01_no_agent.py
"""

import time
import math
import tkinter as tk
import gymnasium as gym
from PIL import Image, ImageTk

TERMINATION_DEG = 40
TIMESTEP = 0.02  # 50Hz


def run():
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env.unwrapped.theta_threshold_radians = TERMINATION_DEG * (math.pi / 180)
    obs, info = env.reset()

    frame = env.render()
    h, w = frame.shape[:2]
    SCALE = 2

    root = tk.Tk()
    root.title("CartPole — No Agent (pole should fall)")
    canvas = tk.Canvas(root, width=w * SCALE, height=h * SCALE)
    canvas.pack()
    status = tk.Label(root, text="", font=("Courier", 11), anchor="w")
    status.pack(fill="x", padx=5, pady=2)

    done = False
    step_count = 0
    t_start = time.monotonic()

    def update():
        nonlocal obs, done, step_count

        if done:
            total = time.monotonic() - t_start
            angle = math.degrees(obs[2])
            status.config(text=f"DONE — {step_count} steps ({step_count * TIMESTEP:.2f}s sim) | "
                              f"angle={angle:+.1f}° | wall={total:.2f}s")
            root.after(4000, root.destroy)
            return

        t_step = time.monotonic()
        obs, reward, terminated, truncated, info = env.step(0)  # Always push left
        done = terminated or truncated
        step_count += 1

        frame = env.render()
        img = Image.fromarray(frame).resize((w * SCALE, h * SCALE), Image.NEAREST)
        photo = ImageTk.PhotoImage(img)
        canvas.create_image(0, 0, anchor=tk.NW, image=photo)
        canvas.image = photo

        angle = math.degrees(obs[2])
        status.config(text=f"Step {step_count} | Angle: {angle:+.1f}°")

        elapsed_ms = int((time.monotonic() - t_step) * 1000)
        root.after(max(1, int(TIMESTEP * 1000) - elapsed_ms), update)

    root.after(100, update)
    root.mainloop()
    env.close()
    print(f"Pole fell after {step_count} steps ({step_count * TIMESTEP:.2f}s)")


if __name__ == "__main__":
    run()
