# Real-Time CartPole with LLM Policy Networks

A small, reproducible repo for the CartPole experiments described in the accompanying post.

Core result:
- **API LLMs were too slow** for this task.
- **Local pretrained Gemma 3 1B** got close with prompt engineering.
- **SFT on synthetic data** made the same 1B model solve CartPole perfectly.

This repo contains only the code and minimal reproduction docs.

If you're looking for the narrative writeup, that's kept separately from the repo.

## What is in here?

Minimal scripts to reproduce the main claims from the writeup:

| Script | What it reproduces |
|---|---|
| `01_no_agent.py` | Pole falls with no controller |
| `02_fake_llm.py` | Slow-controller sanity check |
| `03_baselines.py` | Hand-coded baselines (`simple`, `anticipate`) |
| `04_groq_llm.py` | Groq API live demo (`hold-last` or `noop`) |
| `05_latency_curve.py` | Delay-vs-survival curve |
| `06_local_llm.py` | Local Gemma 3 1B live demo (`base` or `sft`, `hold-last` or `noop`) |
| `07_small_nn_baseline.py` | Tiny 114-parameter NN baseline |
| `08_compare_semantics.py` | Hold-last vs zero-force/no-op comparison |
| `benchmark_groq.py` | Groq model/prompt/latency benchmarking |
| `train_sft_gemma3_1b.py` | SFT training script for Gemma 3 1B |

## Setup

```bash
cd ~/Developer/realtime-cartpole
uv venv --python=3.13
uv pip install -e .
CMAKE_ARGS="-DGGML_CUDA=on" uv pip install llama-cpp-python
```

For the tiny NN baseline only:
```bash
uv pip install torch
```

## Models

This repo expects these model files in `models/`:

### Base model
```bash
mkdir -p models
wget -O models/gemma3-1b-q8.gguf \
  "https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q8_0.gguf"
```

### Fine-tuned model
The final fine-tuned model used in the post is:
- `models/gemma3-1b-cartpole-sft-v2-f16.gguf`

You can regenerate it using `train_sft_gemma3_1b.py` and a GGUF conversion step.

### Groq API key

`04_groq_llm.py` and `benchmark_groq.py` use `GROQ_API_KEY` from the environment by default.
If it isn't set, they fall back to 1Password CLI.

Free tier at [console.groq.com](https://console.groq.com).

## Reproduce the main results

### 1. Pole falls with no controller
```bash
python 01_no_agent.py
```

### 2. Hand-coded baseline solves the task
```bash
python 03_baselines.py anticipate
```

### 3. Groq API is too slow
```bash
python 04_groq_llm.py hold-last
# or
python 04_groq_llm.py noop
```

### 4. Latency cliff
```bash
python 05_latency_curve.py
```

### 5. Best pretrained local LLM
```bash
python 06_local_llm.py base hold-last
# or
python 06_local_llm.py base noop
```

### 6. Fine-tuned local LLM (final demo)
```bash
python 06_local_llm.py sft hold-last
# or
python 06_local_llm.py sft noop
```

### 7. Tiny neural-net baseline
```bash
python 07_small_nn_baseline.py
```

### 8. Semantics comparison
```bash
python 08_compare_semantics.py
# include the API comparison too:
python 08_compare_semantics.py --with-groq
```

## Training the SFT model

`train_sft_gemma3_1b.py` is designed to run inside an Unsloth Docker container on the DGX Spark.

High level:
1. generate 50k synthetic labeled examples from the known good controller
2. LoRA fine-tune Gemma 3 1B with Unsloth
3. save merged weights
4. convert to GGUF for llama.cpp inference

The writeup documents the exact training setup and results.

## Notes

- The repo focuses on **reproducing the main findings**, not preserving every exploratory script.
- CartPole here uses the standard Gymnasium environment with a custom real-time loop. It is not a forked custom environment.
