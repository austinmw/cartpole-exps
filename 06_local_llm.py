"""
Live CartPole demo with local Gemma 3 1B models.

Supports:
- base prompt-engineered model (pretrained)
- fine-tuned SFT model
- hold-last-action or zero-force/no-op semantics

Usage:
  python 06_local_llm.py [base|sft] [hold-last|noop]
"""

import math
import sys
import threading
import time
import tkinter as tk

import gymnasium as gym
from PIL import Image, ImageTk
from llama_cpp import Llama

TERMINATION_DEG = 40
TIMESTEP = 0.02  # 50Hz
BASE_MODEL = "models/gemma3-1b-q8.gguf"
SFT_MODEL = "models/gemma3-1b-cartpole-sft-v2-f16.gguf"

BASE_FEW_SHOT = [
    {"role": "system", "content": "Output 0 or 1. Compute: 1st number + 0.5 * 2nd number. If result > 0: output 1. If result <= 0: output 0."},
    {"role": "user", "content": "[0.10, 0.50]"}, {"role": "assistant", "content": "1"},
    {"role": "user", "content": "[-0.08, -0.40]"}, {"role": "assistant", "content": "0"},
    {"role": "user", "content": "[0.01, -0.05]"}, {"role": "assistant", "content": "0"},
    {"role": "user", "content": "[-0.01, 0.05]"}, {"role": "assistant", "content": "1"},
    {"role": "user", "content": "[0.50, 2.00]"}, {"role": "assistant", "content": "1"},
    {"role": "user", "content": "[-0.50, -2.00]"}, {"role": "assistant", "content": "0"},
    {"role": "user", "content": "[0.05, -0.30]"}, {"role": "assistant", "content": "0"},
    {"role": "user", "content": "[-0.05, 0.30]"}, {"role": "assistant", "content": "1"},
    {"role": "user", "content": "[0.03, 0.10]"}, {"role": "assistant", "content": "1"},
    {"role": "user", "content": "[-0.03, -0.10]"}, {"role": "assistant", "content": "0"},
    {"role": "user", "content": "[0.02, -0.50]"}, {"role": "assistant", "content": "0"},
    {"role": "user", "content": "[-0.02, 0.50]"}, {"role": "assistant", "content": "1"},
]


def step_with_force(env, force_mode: int):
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


def build_model_agent(mode: str):
    if mode == "base":
        model_path = BASE_MODEL
        model = Llama(model_path=model_path, n_gpu_layers=-1, n_ctx=512, verbose=False)
        model.create_chat_completion(messages=[{"role": "user", "content": "hi"}], max_tokens=1, temperature=0)

        def make_messages(obs):
            state = f"[{obs[2]:.2f}, {obs[3]:.2f}]"
            return BASE_FEW_SHOT + [{"role": "user", "content": state}]

    else:
        model_path = SFT_MODEL
        model = Llama(model_path=model_path, n_gpu_layers=-1, n_ctx=256, verbose=False)
        model.create_chat_completion(messages=[{"role": "user", "content": "hi"}], max_tokens=1, temperature=0)

        def make_messages(obs):
            state = f"[{obs[0]:.2f}, {obs[1]:.2f}, {obs[2]:.2f}, {obs[3]:.2f}]"
            return [
                {"role": "system", "content": "Output 0 or 1."},
                {"role": "user", "content": state},
            ]

    return model_path, model, make_messages


def run(mode: str, semantics: str):
    model_path, model, make_messages = build_model_agent(mode)
    print(f"Loading {model_path}...", flush=True)
    print("Warmed up. Starting CartPole...\n")

    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env.unwrapped.theta_threshold_radians = TERMINATION_DEG * (math.pi / 180)
    obs, _ = env.reset()

    frame = env.render()
    h, w = frame.shape[:2]
    scale = 2

    root = tk.Tk()
    root.title(f"CartPole — {mode.upper()} Gemma 3 1B ({semantics})")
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
        messages = make_messages(observation)

        def _worker():
            nonlocal llm_busy, llm_calls, pending_action, llm_latencies
            t = time.monotonic()
            r = model.create_chat_completion(messages=messages, max_tokens=3, temperature=0)
            latency = (time.monotonic() - t) * 1000
            llm_latencies.append(latency)
            llm_calls += 1
            pending_action = parse_action(r["choices"][0]["message"]["content"].strip())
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
            print(f"RESULTS: {mode.upper()} Gemma 3 1B on CartPole ({semantics})")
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
    mode = sys.argv[1] if len(sys.argv) > 1 else "sft"
    semantics = sys.argv[2] if len(sys.argv) > 2 else "hold-last"
    if mode not in {"base", "sft"}:
        raise SystemExit("Usage: python 06_local_llm.py [base|sft] [hold-last|noop]")
    if semantics not in {"hold-last", "noop"}:
        raise SystemExit("Usage: python 06_local_llm.py [base|sft] [hold-last|noop]")
    run(mode, semantics)
