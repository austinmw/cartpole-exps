"""
SFT fine-tuning Gemma 3 1B for CartPole policy — v2.

Changes from v1:
- All 4 state values (position, velocity, angle, angular_velocity)
- 2dp format (matching inference)
- More training steps (500)
- More examples (50k)
- Weighted distribution: heavy on boundary cases near zero
- No GGUF export (do separately)
"""

import random
import math
from datasets import Dataset
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig

# ─── Step 1: Generate training data ─────────────────────────
# Full 4-value state, but the optimal policy still only uses angle + ang_vel.
# The model needs to learn: ignore pos/vel, focus on angle + 0.5*ang_vel.

NUM_EXAMPLES = 50000
random.seed(42)

SYSTEM_PROMPT = "Output 0 or 1."

def generate_data():
    examples = []
    for _ in range(NUM_EXAMPLES):
        # Cart position and velocity (irrelevant to optimal action but present)
        pos = random.gauss(0, 0.5)
        pos = max(-2.4, min(2.4, pos))
        vel = random.gauss(0, 0.5)
        vel = max(-3.0, min(3.0, vel))

        # Angle and angular velocity (these determine the action)
        # Weight toward small values (where CartPole spends most time)
        if random.random() < 0.7:
            # 70% near-zero (where boundary precision matters)
            angle = random.gauss(0, 0.05)
            ang_vel = random.gauss(0, 0.3)
        else:
            # 30% wider range
            angle = random.gauss(0, 0.3)
            ang_vel = random.gauss(0, 1.5)

        angle = max(-0.7, min(0.7, angle))
        ang_vel = max(-3.0, min(3.0, ang_vel))

        # Optimal action: anticipation rule
        val = angle + 0.5 * ang_vel
        action = "1" if val > 0 else "0"

        # Format at 2dp
        state_str = f"[{pos:.2f}, {vel:.2f}, {angle:.2f}, {ang_vel:.2f}]"

        examples.append({
            "state": state_str,
            "action": action,
        })
    return examples

print("Generating training data...")
data = generate_data()
actions = [d["action"] for d in data]
print(f"  Total: {len(data)}, Action 0: {actions.count('0')} ({actions.count('0')/len(data)*100:.1f}%), "
      f"Action 1: {actions.count('1')} ({actions.count('1')/len(data)*100:.1f}%)")

# Format as simple chat conversations
def format_as_chat(example):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["state"]},
            {"role": "assistant", "content": example["action"]},
        ]
    }

dataset = Dataset.from_list([format_as_chat(d) for d in data])
print(f"  Sample: {dataset[0]}")

# ─── Step 2: Load model ─────────────────────────────────────
print("\nLoading Gemma 3 1B with LoRA...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/gemma-3-1b-it",
    max_seq_length=256,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    use_gradient_checkpointing="unsloth",
)

# ─── Step 3: Train ──────────────────────────────────────────
print("\nStarting SFT training (500 steps)...")

training_args = SFTConfig(
    output_dir="./outputs/gemma3-1b-cartpole-sft-v2",
    per_device_train_batch_size=16,
    gradient_accumulation_steps=2,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=30,
    max_steps=500,
    bf16=True,
    logging_steps=25,
    save_steps=250,
    max_seq_length=256,
    seed=42,
)

def formatting_func(examples):
    texts = []
    if isinstance(examples["messages"][0], list):
        for msgs in examples["messages"]:
            texts.append(tokenizer.apply_chat_template(msgs, tokenize=False))
    else:
        texts.append(tokenizer.apply_chat_template(examples["messages"], tokenize=False))
    return texts

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=training_args,
    formatting_func=formatting_func,
)

trainer.train()
print("\nTraining complete!")

# ─── Step 4: Save ───────────────────────────────────────────
print("\nSaving merged model (for GGUF conversion)...")
model.save_pretrained_merged(
    "./outputs/gemma3-1b-cartpole-sft-v2/merged",
    tokenizer,
    save_method="merged_16bit",
)
print("Saved to outputs/gemma3-1b-cartpole-sft-v2/merged/")
