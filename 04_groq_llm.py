"""
Live CartPole demo with Groq llama-3.3-70b.

Supports both delayed-control semantics:
- hold-last-action: repeat previous action while waiting
- no-op: apply zero force while waiting

Usage:
  python 04_groq_llm.py [hold-last|noop]
"""

import math
import os
import subprocess
import sys
import threading
import time
import tkinter as tk

import gymnasium as gym
import httpx
from PIL import Image, ImageTk

TERMINATION_DEG = 40
TIMESTEP = 0.02  # 50Hz
MODEL = "llama-3.3-70b-versatile"
SYSTEM_PROMPT = """You control a cart-pole. Given state [position, velocity, angle, angular_velocity], respond with ONLY 0 (left) or 1 (right).

Examples:
[0.01, 0.05, 0.10, 0.50] -> 1
[-0.02, -0.10, -0.08, -0.40] -> 0
[0.00, 0.00, -0.15, -0.90] -> 0"""


def get_api_key():
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key
    result = subprocess.run(
        ["op", "read", "op://Agent/GROQ_API_KEY/credential"],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()
    raise SystemExit("Set GROQ_API_KEY or install/login to 1Password CLI")


def step_with_force(env, force_mode: int):
    """Apply left (-1), no-op (0), or right (+1) force to CartPole."""
    u = env.unwrapped
    x, x_dot, theta, theta_dot = u.state

    force = u.force_mag if force_mode == 1 else (-u.force_mag if force_mode == -1 else 0.0)
    costheta = math.cos(theta)
    sintheta = math.sin(theta)
    temp = (force + u.polemass_length * theta_dot**2 * sintheta) / u.total_mass
    thetaacc = (u.gravity * sintheta - costheta * temp) / (
        u.length * (4.0 / 3.0 - u.masspole * costheta**2 / u.total_mass)
    )
    xacc = temp - u.polemass_length * thetaacc * costheta / u.total_mass

    x = x + u.tau * x_dot
    x_dot = x_dot + u.tau * xacc
    theta = theta + u.tau * theta_dot
    theta_dot = theta_dot + u.tau * thetaacc
    u.state = (x, x_dot, theta, theta_dot)

    terminated = bool(
        x < -u.x_threshold or x > u.x_threshold or theta < -u.theta_threshold_radians or theta > u.theta_threshold_radians
    )
    return u.state, terminated


def parse_action(text: str):
    for c in text.strip():
        if c in ("0", "1"):
            return int(c)
    return None


def run(semantics: str):
    api_key = get_api_key()
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    url = "https://api.groq.com/openai/v1/chat/completions"

    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env.unwrapped.theta_threshold_radians = TERMINATION_DEG * (math.pi / 180)
    obs, _ = env.reset()

    frame = env.render()
    h, w = frame.shape[:2]
    scale = 2

    root = tk.Tk()
    root.title(f"CartPole — Groq {MODEL} ({semantics})")
    canvas = tk.Canvas(root, width=w * scale, height=h * scale)
    canvas.pack()
    status = tk.Label(root, text="", font=("Courier", 11), anchor="w")
    status.pack(fill="x", padx=5, pady=2)
    stats = tk.Label(root, text="", font=("Courier", 10), anchor="w", fg="gray")
    stats.pack(fill="x", padx=5, pady=2)

    pending_action = None
    current_action = 0
    llm_busy = False
    llm_calls = 0
    wait_steps = 0
    llm_latencies = []
    done = False
    step_count = 0
    t_start = time.monotonic()

    def request_action(observation):
        nonlocal llm_busy, llm_calls, pending_action, llm_latencies
        if llm_busy:
            return
        llm_busy = True
        state_str = f"[{observation[0]:.3f}, {observation[1]:.3f}, {observation[2]:.3f}, {observation[3]:.3f}]"

        def _worker():
            nonlocal llm_busy, llm_calls, pending_action, llm_latencies
            payload = {
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": state_str},
                ],
                "max_tokens": 5,
                "temperature": 0,
                "stream": False,
            }
            t = time.monotonic()
            try:
                with httpx.Client(timeout=10.0) as client:
                    resp = client.post(url, headers=headers, json=payload)
                text = resp.json()["choices"][0]["message"]["content"].strip()
            except Exception:
                text = ""
            latency = (time.monotonic() - t) * 1000
            llm_calls += 1
            llm_latencies.append(latency)
            pending_action = parse_action(text)
            llm_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    def update():
        nonlocal obs, done, step_count, wait_steps, pending_action, current_action
        if done:
            total = time.monotonic() - t_start
            sl = sorted(llm_latencies) if llm_latencies else [0]
            p50 = sl[len(sl)//2]
            p95 = sl[min(int(len(sl)*0.95), len(sl)-1)]
            status.config(text=f"DONE — {step_count} steps, {llm_calls} model calls, wall={total:.2f}s")
            stats.config(text=f"Latency P50:{p50:.0f}ms P95:{p95:.0f}ms | wait steps:{wait_steps}")
            print("\n" + "━" * 60)
            print(f"RESULTS: Groq {MODEL} on CartPole ({semantics})")
            print("━" * 60)
            print(f"  Steps: {step_count} | Model calls: {llm_calls} | Wait steps: {wait_steps}")
            print(f"  Latency P50: {p50:.0f}ms | P95: {p95:.0f}ms | Range: {min(sl):.0f}-{max(sl):.0f}ms")
            root.after(5000, root.destroy)
            return

        request_action(obs)

        if pending_action is None:
            force_mode = 0 if semantics == "noop" else (-1 if current_action == 0 else 1)
            action_label = "NO-OP" if semantics == "noop" else ("LEFT" if current_action == 0 else "RIGHT")
            wait_steps += 1
        else:
            current_action = pending_action
            force_mode = -1 if current_action == 0 else 1
            action_label = "LEFT" if current_action == 0 else "RIGHT"
            pending_action = None

        obs, done_flag = step_with_force(env, force_mode)
        step_count += 1
        done = done_flag or step_count >= 500

        frame = env.render()
        img = Image.fromarray(frame).resize((w * scale, h * scale), Image.NEAREST)
        photo = ImageTk.PhotoImage(img)
        canvas.create_image(0, 0, anchor=tk.NW, image=photo)
        canvas.image = photo

        angle = math.degrees(obs[2])
        waiting = " [thinking]" if llm_busy else ""
        status.config(text=f"Step {step_count} | Action: {action_label:<5} | Angle: {angle:+.1f}°{waiting}")
        if llm_latencies:
            avg = sum(llm_latencies) / len(llm_latencies)
            stats.config(text=f"Avg latency: {avg:.0f}ms | Wait steps: {wait_steps} | Calls: {llm_calls}")
        root.after(int(TIMESTEP * 1000), update)

    root.after(100, update)
    root.mainloop()
    env.close()


if __name__ == "__main__":
    semantics = sys.argv[1] if len(sys.argv) > 1 else "hold-last"
    if semantics not in {"hold-last", "noop"}:
        raise SystemExit("Usage: python 04_groq_llm.py [hold-last|noop]")
    run(semantics)
