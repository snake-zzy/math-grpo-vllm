# Math GRPO vLLM

This project studies SFT and GRPO post-training for small LLM mathematical reasoning, and evaluates the trained models with vLLM serving benchmarks.

## Project Overview

We fine-tune Qwen2.5-1.5B-Instruct on mathematical reasoning data using LoRA-SFT and then perform GRPO post-training with custom reward functions.

The project compares:

- Base model
- SFT model
- SFT + GRPO model

on both task performance and serving performance.

## Main Features

- LoRA-SFT for mathematical reasoning format learning
- GRPO post-training with accuracy, format, and length rewards
- Evaluation of answer accuracy, format compliance, extraction failure rate, and output length
- vLLM serving benchmark with different concurrency settings
- BF16 vs quantized inference comparison
- TTFT, TPOT, tokens/s, latency, and GPU memory analysis

## Repository Structure

```text
configs/        Training and serving configurations
scripts/        Data preparation, training, evaluation, and benchmark scripts
experiments/    Experiment records and parameter comparisons
docs/           Technical notes and project report
assets/         Figures used in README and reports
cat >> README.md <<'EOF'

## How to Run

### 1. Install dependencies

For training:

```bash
conda create -n qwen-grpo python=3.10 -y
conda activate qwen-grpo
pip install -U pip
pip install -r requirements.txt
```

If vLLM causes dependency conflicts, it is recommended to create a separate environment:

```bash
conda create -n vllm python=3.10 -y
conda activate vllm
pip install -U vllm openai pandas bitsandbytes
```

### 2. Prepare data

```bash
conda activate qwen-grpo
python scripts/prepare_data.py
```

### 3. Train LoRA-SFT

```bash
conda activate qwen-grpo
accelerate launch --num_processes 1 scripts/train_sft.py
```

### 4. Merge SFT LoRA adapter

```bash
python scripts/merge_lora.py \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter outputs/sft_lora/final \
  --out models/qwen2.5-1.5b-sft-merged
```

### 5. Train GRPO

```bash
conda activate qwen-grpo
accelerate launch --num_processes 1 scripts/train_grpo.py
```

### 6. Merge GRPO LoRA adapter

```bash
python scripts/merge_lora.py \
  --base_model models/qwen2.5-1.5b-sft-merged \
  --adapter outputs/grpo_lora/final \
  --out models/qwen2.5-1.5b-grpo-merged
```

### 7. Evaluate models

```bash
python scripts/eval_math.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --data data/gsm8k_grpo \
  --split test \
  --limit 500 \
  --out results/base_eval.jsonl

python scripts/eval_math.py \
  --model models/qwen2.5-1.5b-sft-merged \
  --data data/gsm8k_grpo \
  --split test \
  --limit 500 \
  --out results/sft_eval.jsonl

python scripts/eval_math.py \
  --model models/qwen2.5-1.5b-grpo-merged \
  --data data/gsm8k_grpo \
  --split test \
  --limit 500 \
  --out results/grpo_eval.jsonl
```

### 8. Start vLLM serving

```bash
conda activate vllm
bash scripts/serve_vllm_bf16.sh
```

### 9. Run vLLM benchmark

Open another terminal and run:

```bash
conda activate vllm
bash scripts/bench_vllm.sh
```

### 10. Check experiment results

Main experiment records are stored in:

```text
experiments/summary.csv
experiments/runs/
results/
```

Large files such as model checkpoints, merged models, datasets, and full logs are not uploaded to GitHub.

