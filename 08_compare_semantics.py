"""
Compare hold-last-action vs zero-force / no-op semantics.

By default runs only local models + baselines.
Pass --with-groq to include the expensive API comparison.

Usage:
  python 08_compare_semantics.py
  python 08_compare_semantics.py --with-groq
"""

import math
import os
import statistics
import subprocess
import sys
import time

import gymnasium as gym
import httpx
from llama_cpp import Llama

THRESHOLD_DEG = 40
TAU_MS = 20.0


def make_env():
    env = gym.make("CartPole-v1")
    env.unwrapped.theta_threshold_radians = THRESHOLD_DEG * (math.pi / 180)
    env.reset()
    return env


def step_with_force(env, force_mode):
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


def run_constant_force_episode(force_mode, max_steps=500):
    env = make_env()
    obs, _ = env.reset()
    env.unwrapped.theta_threshold_radians = THRESHOLD_DEG * (math.pi / 180)
    steps = 0
    while steps < max_steps:
        obs, done = step_with_force(env, force_mode)
        steps += 1
        if done:
            env.close()
            return steps
    env.close()
    return steps


def run_episode(agent_fn, semantics, initial_prev_action=None, max_steps=500):
    env = make_env()
    obs, _ = env.reset()
    env.unwrapped.theta_threshold_radians = THRESHOLD_DEG * (math.pi / 180)
    prev_action = initial_prev_action
    steps = 0
    latencies = []

    while steps < max_steps:
        action, latency_ms = agent_fn(obs)
        latencies.append(latency_ms)
        delay_steps = max(1, math.ceil(latency_ms / TAU_MS))

        for _ in range(delay_steps - 1):
            if semantics == "hold-last":
                force_mode = -1 if (prev_action == 0 or prev_action is None) else 1
            else:
                force_mode = 0
            obs, done = step_with_force(env, force_mode)
            steps += 1
            if done or steps >= max_steps:
                env.close()
                return steps, latencies

        prev_action = action
        force_mode = -1 if action == 0 else 1
        obs, done = step_with_force(env, force_mode)
        steps += 1
        if done or steps >= max_steps:
            env.close()
            return steps, latencies

    env.close()
    return steps, latencies


def summarize(name, results, latencies=None):
    mean = statistics.mean(results)
    med = statistics.median(results)
    perfect = sum(1 for r in results if r >= 500)
    out = f"{name:<24} mean={mean:>5.0f}  med={med:>5.0f}  min={min(results):>3}  max={max(results):>3}  perfect={perfect}/{len(results)}"
    if latencies:
        all_l = [x for sub in latencies for x in sub]
        sl = sorted(all_l)
        out += f"  lat_p50={sl[len(sl)//2]:.0f}ms"
    print(out)


def fake_right(obs):
    return 1, 100.0


def delayed_optimal(delay_ms):
    def f(obs):
        _, _, angle, ang_vel = obs
        return (1 if (angle + 0.5 * ang_vel) > 0 else 0), delay_ms
    return f


def load_base_agent():
    model = Llama(model_path="models/gemma3-1b-q8.gguf", n_gpu_layers=-1, n_ctx=512, verbose=False)
    model.create_chat_completion(messages=[{"role": "user", "content": "hi"}], max_tokens=1, temperature=0)
    few_shot = [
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

    def f(obs):
        state = f"[{obs[2]:.2f}, {obs[3]:.2f}]"
        t = time.monotonic()
        r = model.create_chat_completion(messages=few_shot + [{"role": "user", "content": state}], max_tokens=3, temperature=0)
        latency = (time.monotonic() - t) * 1000
        text = r["choices"][0]["message"]["content"].strip()
        action = 0
        for c in text:
            if c in ("0", "1"):
                action = int(c)
                break
        return action, latency
    return f


def load_sft_agent():
    model = Llama(model_path="models/gemma3-1b-cartpole-sft-v2-f16.gguf", n_gpu_layers=-1, n_ctx=256, verbose=False)
    model.create_chat_completion(messages=[{"role": "user", "content": "hi"}], max_tokens=1, temperature=0)

    def f(obs):
        state = f"[{obs[0]:.2f}, {obs[1]:.2f}, {obs[2]:.2f}, {obs[3]:.2f}]"
        t = time.monotonic()
        r = model.create_chat_completion(
            messages=[{"role": "system", "content": "Output 0 or 1."}, {"role": "user", "content": state}],
            max_tokens=3,
            temperature=0,
        )
        latency = (time.monotonic() - t) * 1000
        text = r["choices"][0]["message"]["content"].strip()
        action = 0
        for c in text:
            if c in ("0", "1"):
                action = int(c)
                break
        return action, latency
    return f


def load_groq_agent():
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        result = subprocess.run(["op", "read", "op://Agent/GROQ_API_KEY/credential"], capture_output=True, text=True)
        key = result.stdout.strip()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    url = "https://api.groq.com/openai/v1/chat/completions"
    system = """You control a cart-pole. Given state [position, velocity, angle, angular_velocity], respond with ONLY 0 (left) or 1 (right).

Examples:
[0.01, 0.05, 0.10, 0.50] -> 1
[-0.02, -0.10, -0.08, -0.40] -> 0
[0.00, 0.00, -0.15, -0.90] -> 0"""

    def f(obs):
        state = f"[{obs[0]:.3f}, {obs[1]:.3f}, {obs[2]:.3f}, {obs[3]:.3f}]"
        payload = {
            "model": "llama-3.3-70b-versatile",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": state}],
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
        action = 0
        for c in text:
            if c in ("0", "1"):
                action = int(c)
                break
        return action, latency
    return f


def main(with_groq=False):
    print("Comparing hold-last-action vs zero-force / no-op semantics\n")

    # no-agent
    results = [run_constant_force_episode(-1) for _ in range(5)]
    summarize("No agent HL-left", list(results))
    results = [run_constant_force_episode(0) for _ in range(5)]
    summarize("No agent NO", list(results))
    print()

    # fake + optimal
    for name, agent in [("Fake 100ms", fake_right), ("Optimal 100ms", delayed_optimal(100.0))]:
        results, lats = zip(*[run_episode(agent, "hold-last", initial_prev_action=0) for _ in range(5)])
        summarize(name + " HL", list(results), list(lats))
        results, lats = zip(*[run_episode(agent, "noop", initial_prev_action=None) for _ in range(5)])
        summarize(name + " NO", list(results), list(lats))
        print()

    # local models
    for name, loader in [("Base Gemma 3 1B", load_base_agent), ("SFT Gemma 3 1B", load_sft_agent)]:
        agent = loader()
        results, lats = zip(*[run_episode(agent, "hold-last", initial_prev_action=0) for _ in range(5)])
        summarize(name + " HL", list(results), list(lats))
        results, lats = zip(*[run_episode(agent, "noop", initial_prev_action=None) for _ in range(5)])
        summarize(name + " NO", list(results), list(lats))
        print()

    if with_groq:
        groq = load_groq_agent()
        results, lats = zip(*[run_episode(groq, "hold-last", initial_prev_action=0) for _ in range(2)])
        summarize("Groq llama-3.3 HL", list(results), list(lats))
        results, lats = zip(*[run_episode(groq, "noop", initial_prev_action=None) for _ in range(2)])
        summarize("Groq llama-3.3 NO", list(results), list(lats))


if __name__ == "__main__":
    main(with_groq=("--with-groq" in sys.argv))
