import re
import torch
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import GRPOTrainer, GRPOConfig

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

def normalize_number(text: str) -> str:
    text = str(text).replace(",", "").strip()
    m = re.findall(r"-?\d+(?:\.\d+)?", text)
    return m[-1] if m else text

def get_completion_text(completion):
    # conversational format: completion is usually [{"role": "assistant", "content": "..."}]
    if isinstance(completion, list):
        return completion[0]["content"]
    return str(completion)

def extract_answer(text: str):
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.S)
    if m:
        return normalize_number(m.group(1))
    # fallback: last number in the whole response
    return normalize_number(text)

def accuracy_reward(completions, answer, log_metric=None, log_extra=None, **kwargs):
    preds = []
    rewards = []

    for comp, gt in zip(completions, answer):
        text = get_completion_text(comp)
        pred = extract_answer(text)
        gt = normalize_number(gt)
        preds.append(pred)
        rewards.append(1.0 if pred == gt else 0.0)

    if log_metric:
        log_metric("reward_accuracy", sum(rewards) / max(1, len(rewards)))
    if log_extra:
        log_extra("pred_answer", preds)
        log_extra("gold_answer", list(answer))

    return rewards

def format_reward(completions, **kwargs):
    rewards = []
    pattern = r"^\s*<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*$"

    for comp in completions:
        text = get_completion_text(comp)
        rewards.append(1.0 if re.match(pattern, text, re.S) else 0.0)

    return rewards

def length_reward(completion_ids, **kwargs):
    # 轻微惩罚过短或过长，不要让模型只输出答案，也不要无限长推理
    rewards = []
    for ids in completion_ids:
        n = len(ids)
        if 32 <= n <= 384:
            rewards.append(0.5)
        elif n < 32:
            rewards.append(0.0)
        else:
            rewards.append(0.1)
    return rewards

def main():
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    train_ds = load_from_disk("data/gsm8k_grpo")["train"]

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    args = GRPOConfig(
    output_dir="outputs/grpo_lora_direct",

    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_generations=8,

    # 当前 TRL 版本不支持 max_prompt_length，所以不要写
    max_completion_length=256,

    max_steps=500,
    learning_rate=5e-6,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",

    beta=0.0,
    temperature=0.8,
    top_p=0.95,

    logging_steps=1,
    save_steps=100,
    save_total_limit=3,

    bf16=torch.cuda.is_bf16_supported(),
    fp16=not torch.cuda.is_bf16_supported(),

    gradient_checkpointing=True,
    remove_unused_columns=False,

    log_completions=True,
    num_completions_to_print=4,

    report_to=["tensorboard"],
    reward_weights=[1.0, 0.1, 0.1],
)

    trainer = GRPOTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        reward_funcs=[accuracy_reward, format_reward, length_reward],
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model("outputs/grpo_lora_direct/final")

if __name__ == "__main__":
    main()