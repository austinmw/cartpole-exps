"""
Benchmark Groq LLM models for CartPole policy inference.

Tests model format compliance, correctness, and latency statistics.

Usage:
  python benchmark_groq.py models         # Test all models for format compliance
  python benchmark_groq.py latency        # 50-call latency profile on best models
  python benchmark_groq.py prompts        # Compare prompt strategies

Requires `GROQ_API_KEY` as an environment variable.
If unset, the script falls back to reading the key via 1Password CLI.
"""

import os
import subprocess
import sys
import time
import json
import statistics
import httpx


# ─── API setup ───────────────────────────────────────────────────

def get_api_key():
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key
    try:
        result = subprocess.run(
            ["op", "read", "op://Agent/GROQ_API_KEY/credential"],
            capture_output=True, text=True
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except FileNotFoundError:
        pass
    print("Error: Set GROQ_API_KEY env var or install 1Password CLI.")
    sys.exit(1)


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


# ─── Prompts ─────────────────────────────────────────────────────

SYSTEM_PROMPT = """You control a cart-pole. Given state [position, velocity, angle, angular_velocity], respond with ONLY 0 (left) or 1 (right).

Examples:
[0.01, 0.05, 0.10, 0.50] -> 1
[-0.02, -0.10, -0.08, -0.40] -> 0
[0.00, 0.00, -0.15, -0.90] -> 0"""

SYSTEM_PROMPT_ASSERTIVE = """Cart-pole controller. You MUST output exactly one character: 0 or 1. No other text.

Rule: if angle > 0 (leaning right), output 1 (push right). If angle < 0 (leaning left), output 0 (push left).

State format: [position, velocity, angle, angular_velocity]

[0.01, 0.05, 0.10, 0.50] -> 1
[-0.02, -0.10, -0.08, -0.40] -> 0
[0.00, 0.00, -0.15, -0.90] -> 0
[0.05, 0.20, 0.20, 1.20] -> 1
[-0.10, -0.15, -0.18, -0.90] -> 0
[0.00, 0.01, 0.02, 0.05] -> 1"""

SYSTEM_PROMPT_TERSE = """Output 0 or 1 only.
[0.01, 0.05, 0.10, 0.50] -> 1
[-0.02, -0.10, -0.08, -0.40] -> 0
[0.00, 0.00, -0.15, -0.90] -> 0
[0.05, 0.20, 0.20, 1.20] -> 1
[-0.10, -0.15, -0.18, -0.90] -> 0
[0.00, 0.01, 0.02, 0.05] -> 1"""


# ─── Test states ─────────────────────────────────────────────────

TEST_STATES = [
    {"state": "[0.02, 0.15, 0.08, 0.42]", "correct": "1"},
    {"state": "[-0.01, -0.05, -0.12, -0.65]", "correct": "0"},
    {"state": "[0.00, 0.00, 0.03, 0.10]", "correct": "1"},
    {"state": "[0.15, 0.30, -0.05, -0.20]", "correct": "0"},
    {"state": "[-0.20, -0.10, 0.15, 0.80]", "correct": "1"},
    {"state": "[0.10, 0.05, -0.25, -1.10]", "correct": "0"},
    {"state": "[0.00, 0.00, 0.01, -0.05]", "correct": "1"},
    {"state": "[0.00, 0.00, -0.01, 0.05]", "correct": "0"},
    {"state": "[0.05, 0.20, 0.20, 1.20]", "correct": "1"},
    {"state": "[-0.10, -0.15, -0.18, -0.90]", "correct": "0"},
]


# ─── API call ────────────────────────────────────────────────────

def call_groq(api_key, model, state, system_prompt=SYSTEM_PROMPT,
              max_tokens=5, temperature=0, stream=True):
    """Call Groq streaming API. Returns (response_text, ttft_ms, total_ms)."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": state},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }

    t_start = time.monotonic()
    ttft = None
    full_response = ""

    if stream:
        with httpx.Client(timeout=15.0) as client:
            with client.stream("POST", GROQ_URL, headers=headers, json=payload) as resp:
                for line in resp.iter_lines():
                    if line.startswith("data: "):
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            delta = chunk["choices"][0]["delta"]
                            if "content" in delta and delta["content"]:
                                if ttft is None:
                                    ttft = time.monotonic() - t_start
                                full_response += delta["content"]
                        except (json.JSONDecodeError, KeyError):
                            pass
    else:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(GROQ_URL, headers=headers, json=payload)
        data = resp.json()
        if "error" in data:
            full_response = ""
        else:
            full_response = data["choices"][0]["message"]["content"] or ""

    total = time.monotonic() - t_start
    return full_response.strip(), (ttft or total) * 1000, total * 1000


def parse_action(response):
    """Extract 0 or 1 from model response."""
    for char in response.strip():
        if char in ("0", "1"):
            return char
    return None


def percentile(data, pct):
    k = (len(data) - 1) * (pct / 100)
    f = int(k)
    c = min(f + 1, len(data) - 1)
    return data[f] + (k - f) * (data[c] - data[f])


# ─── Test: model compliance ──────────────────────────────────────

ALL_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "gemma2-9b-it",
]


def test_models(api_key):
    """Test all models for format compliance and correctness."""
    print("=" * 90)
    print("MODEL COMPLIANCE TEST — 10 states per model")
    print("=" * 90)

    results = []
    for model in ALL_MODELS:
        print(f"\nTesting: {model} ...", end=" ", flush=True)
        valid, correct, ttfts, totals, samples = 0, 0, [], [], []

        for test in TEST_STATES:
            try:
                resp, ttft, total = call_groq(api_key, model, test["state"])
                ttfts.append(ttft)
                totals.append(total)
                samples.append(resp[:20])
                action = parse_action(resp)
                if action:
                    valid += 1
                    if action == test["correct"]:
                        correct += 1
            except Exception as e:
                samples.append(f"ERR:{e}"[:20])
            time.sleep(0.5)

        med = statistics.median(totals) if totals else 0
        print(f"valid={valid}/10 correct={correct}/10 median={med:.0f}ms")
        results.append((model, valid, correct, med, samples[:3]))
        time.sleep(1)

    print(f"\n{'Model':<50} {'Valid':>5} {'Corr':>5} {'Med ms':>8} {'Samples'}")
    print("-" * 90)
    for model, valid, correct, med, samples in results:
        s = [repr(x)[:15] for x in samples]
        ok = " ✓" if valid >= 8 else ""
        print(f"{model:<50} {valid:>5} {correct:>5} {med:>8.0f} {s}{ok}")


# ─── Test: latency stats ─────────────────────────────────────────

FAST_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]


def test_latency(api_key, num_calls=50):
    """Detailed latency profile on the viable models."""
    print("=" * 90)
    print(f"LATENCY PROFILE — {num_calls} calls per model (streaming)")
    print("=" * 90)

    for model in FAST_MODELS:
        print(f"\nTesting: {model} ({num_calls} calls) ", end="", flush=True)
        ttfts, totals, valid = [], [], 0

        for i in range(num_calls):
            state = TEST_STATES[i % len(TEST_STATES)]["state"]
            try:
                resp, ttft, total = call_groq(api_key, model, state)
                ttfts.append(ttft)
                totals.append(total)
                if parse_action(resp):
                    valid += 1
                if i % 10 == 9:
                    print(".", end="", flush=True)
            except Exception:
                pass
            time.sleep(0.5)

        print(" done")
        ts = sorted(totals)
        fs = sorted(ttfts)

        print(f"\n  {model}")
        print(f"  {'─' * 60}")
        print(f"  Valid: {valid}/{num_calls} ({valid / num_calls * 100:.0f}%)")
        print(f"\n  {'Metric':<20} {'TTFT (ms)':>12} {'End-to-End (ms)':>16}")
        print(f"  {'─' * 50}")
        for label, pct in [("Min", 0), ("P25", 25), ("Median", 50), ("P75", 75),
                           ("P90", 90), ("P95", 95), ("P99", 99), ("Max", 100)]:
            tv = min(fs) if pct == 0 else (max(fs) if pct == 100 else percentile(fs, pct))
            ev = min(ts) if pct == 0 else (max(ts) if pct == 100 else percentile(ts, pct))
            print(f"  {label:<20} {tv:>12.0f} {ev:>16.0f}")

        # Distribution
        print(f"\n  End-to-End distribution:")
        for lo, hi in [(0, 100), (100, 150), (150, 200), (200, 300), (300, 500), (500, 9999)]:
            count = sum(1 for t in totals if lo <= t < hi)
            bar = "█" * count
            label = f"{lo}-{hi}ms" if hi < 9999 else f"{lo}ms+"
            print(f"    {label:<12} {count:>3} {bar}")
        print()
        time.sleep(1)


# ─── Test: prompt strategies ─────────────────────────────────────

def test_prompts(api_key, num_calls=30):
    """Compare prompt formats on the two viable models."""
    prompts = {
        "few_shot": SYSTEM_PROMPT,
        "assertive": SYSTEM_PROMPT_ASSERTIVE,
        "terse": SYSTEM_PROMPT_TERSE,
    }

    print("=" * 100)
    print(f"PROMPT COMPARISON — {num_calls} calls per combo")
    print("=" * 100)

    results = []
    for model in FAST_MODELS:
        for name, prompt in prompts.items():
            label = f"{model} / {name}"
            print(f"Testing: {label} ...", end=" ", flush=True)
            valid, correct, totals = 0, 0, []

            for i in range(num_calls):
                test = TEST_STATES[i % len(TEST_STATES)]
                try:
                    resp, _, total = call_groq(api_key, model, test["state"],
                                               system_prompt=prompt)
                    totals.append(total)
                    action = parse_action(resp)
                    if action:
                        valid += 1
                        if action == test["correct"]:
                            correct += 1
                except Exception:
                    pass
                time.sleep(0.5)

            med = statistics.median(totals) if totals else 0
            p95 = percentile(sorted(totals), 95) if len(totals) > 1 else med
            results.append((model, name, valid, correct, num_calls, med, p95))
            print(f"valid={valid}/{num_calls} med={med:.0f}ms")
            time.sleep(1)

    print(f"\n{'Model':<30} {'Prompt':<12} {'Valid':>5} {'Corr':>5} {'Med':>7} {'P95':>7}")
    print("-" * 100)
    for model, name, valid, correct, total, med, p95 in results:
        ok = " ✓" if valid / total >= 0.9 and correct / total >= 0.6 else ""
        print(f"{model:<30} {name:<12} {valid:>5} {correct:>5} {med:>6.0f}ms {p95:>6.0f}ms{ok}")


# ─── Main ────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("models", "latency", "prompts"):
        print(__doc__)
        sys.exit(1)

    api_key = get_api_key()
    cmd = sys.argv[1]

    if cmd == "models":
        test_models(api_key)
    elif cmd == "latency":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
        test_latency(api_key, num_calls=n)
    elif cmd == "prompts":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
        test_prompts(api_key, num_calls=n)


if __name__ == "__main__":
    main()
