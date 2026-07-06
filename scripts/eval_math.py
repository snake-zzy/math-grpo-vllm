import argparse
import json
import os
import re
from typing import Any, Dict, List, Tuple

import torch
from datasets import load_from_disk
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def normalize_number(text: str) -> str:
    """
    把答案中的数字规范化：
    例如 "1,234" -> "1234"
    例如 "The answer is 42." -> "42"
    """
    if text is None:
        return ""

    text = str(text).replace(",", "").strip()
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)

    if len(numbers) == 0:
        return ""

    return numbers[-1]


def extract_answer(text: str) -> Tuple[str, bool]:
    """
    从模型输出中抽取最终答案。

    优先抽取：
    <answer>...</answer>

    如果没有这个标签，就退而求其次抽取最后一个数字。
    返回：
    - pred_answer: 抽取出的答案
    - extract_failed: 是否抽取失败
    """
    if text is None:
        return "", True

    # 优先从 <answer>...</answer> 中抽取
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.S)

    if match:
        answer_text = match.group(1)
        pred = normalize_number(answer_text)
        return pred, pred == ""

    # 如果没有 answer 标签，就取全文最后一个数字
    pred = normalize_number(text)
    return pred, pred == ""


def check_format(text: str) -> bool:
    """
    检查模型输出是否符合要求格式：

    <reasoning>
    ...
    </reasoning>
    <answer>
    ...
    </answer>
    """
    if text is None:
        return False

    pattern = r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>"
    return re.search(pattern, text, re.S) is not None


def get_user_question(prompt: Any) -> str:
    """
    从 prompt 里取出用户问题，方便写入 jsonl。
    """
    if isinstance(prompt, list):
        for msg in prompt:
            if isinstance(msg, dict) and msg.get("role") == "user":
                return msg.get("content", "")
    return str(prompt)


def build_prompt_text(tokenizer, prompt: Any) -> str:
    """
    把数据集里的 prompt 转成模型可以输入的文本。

    我们的 prepare_data.py 里，prompt 是 chat 格式：
    [
      {"role": "system", "content": "..."},
      {"role": "user", "content": "..."}
    ]

    对 Qwen2.5-Instruct，应该用 tokenizer.apply_chat_template。
    """
    if isinstance(prompt, list):
        return tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
        )

    return str(prompt)


def generate_one(
    model,
    tokenizer,
    prompt_text: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> Tuple[str, int]:
    """
    对单个样本生成答案。
    返回：
    - output_text: 模型生成文本
    - output_tokens: 生成 token 数量
    """
    device = model.device

    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        padding=False,
        truncation=True,
        max_length=2048,
    ).to(device)

    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
    }

    if temperature > 0:
        generation_kwargs.update(
            {
                "do_sample": True,
                "temperature": temperature,
                "top_p": top_p,
            }
        )
    else:
        generation_kwargs.update(
            {
                "do_sample": False,
            }
        )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            **generation_kwargs,
        )

    input_len = inputs["input_ids"].shape[-1]
    new_tokens = outputs[0][input_len:]
    output_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    output_tokens = len(new_tokens)

    return output_text, output_tokens


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--out", type=str, required=True)

    parser.add_argument("--max_new_tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.95)

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    print(f"Loading dataset from: {args.data}")
    dataset_dict = load_from_disk(args.data)
    dataset = dataset_dict[args.split]

    if args.limit is not None and args.limit > 0:
        dataset = dataset.select(range(min(args.limit, len(dataset))))

    print(f"Loading model: {args.model}")

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto",
        attn_implementation="sdpa",
    )

    model.eval()

    total = 0
    correct = 0
    format_ok_count = 0
    extract_fail_count = 0
    total_output_tokens = 0

    results: List[Dict[str, Any]] = []

    for example in tqdm(dataset, desc="Evaluating"):
        prompt = example["prompt"]
        gold_answer = normalize_number(example["answer"])
        question = get_user_question(prompt)

        prompt_text = build_prompt_text(tokenizer, prompt)

        output_text, output_tokens = generate_one(
            model=model,
            tokenizer=tokenizer,
            prompt_text=prompt_text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )

        pred_answer, extract_failed = extract_answer(output_text)
        format_ok = check_format(output_text)
        is_correct = pred_answer == gold_answer

        total += 1
        correct += int(is_correct)
        format_ok_count += int(format_ok)
        extract_fail_count += int(extract_failed)
        total_output_tokens += output_tokens

        results.append(
            {
                "question": question,
                "gold_answer": gold_answer,
                "pred_answer": pred_answer,
                "correct": is_correct,
                "format_ok": format_ok,
                "extract_failed": extract_failed,
                "output_tokens": output_tokens,
                "output_text": output_text,
            }
        )

    accuracy = correct / total if total > 0 else 0.0
    format_ok_rate = format_ok_count / total if total > 0 else 0.0
    extract_fail_rate = extract_fail_count / total if total > 0 else 0.0
    avg_output_tokens = total_output_tokens / total if total > 0 else 0.0

    summary = {
        "model": args.model,
        "data": args.data,
        "split": args.split,
        "num_examples": total,
        "accuracy": accuracy,
        "format_ok_rate": format_ok_rate,
        "extract_fail_rate": extract_fail_rate,
        "avg_output_tokens": avg_output_tokens,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary_path = args.out.replace(".jsonl", "_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nEvaluation Summary")
    print("==================")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nDetailed results saved to: {args.out}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()