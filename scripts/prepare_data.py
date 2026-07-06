import re
from datasets import load_dataset, DatasetDict

SYSTEM_PROMPT = """你是一个严谨的数学推理助手。
请先给出简洁推理过程，再给出最终答案。
输出格式必须为：
<reasoning>
推理过程
</reasoning>
<answer>最终答案</answer>
"""

def extract_gsm8k_answer(answer_text: str) -> str:
    if "####" in answer_text:
        ans = answer_text.split("####")[-1].strip()
    else:
        ans = answer_text.strip()
    ans = ans.replace(",", "")
    return ans

def normalize_number(text: str) -> str:
    text = str(text).replace(",", "").strip()
    m = re.findall(r"-?\d+(?:\.\d+)?", text)
    return m[-1] if m else text

def build_sft(example):
    question = example["question"].strip()
    full_answer = example["answer"].strip()
    final_answer = extract_gsm8k_answer(full_answer)

    reasoning = full_answer.split("####")[0].strip() if "####" in full_answer else full_answer

    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "completion": [
            {
                "role": "assistant",
                "content": (
                    f"<reasoning>\n{reasoning}\n</reasoning>\n"
                    f"<answer>{normalize_number(final_answer)}</answer>"
                ),
            }
        ],
    }

def build_grpo(example):
    question = example["question"].strip()
    final_answer = normalize_number(extract_gsm8k_answer(example["answer"]))

    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "answer": final_answer,
    }

def main():
    raw = load_dataset("openai/gsm8k", "main")

    sft = DatasetDict({
        "train": raw["train"].map(build_sft, remove_columns=raw["train"].column_names),
        "test": raw["test"].map(build_sft, remove_columns=raw["test"].column_names),
    })

    grpo = DatasetDict({
        "train": raw["train"].map(build_grpo, remove_columns=raw["train"].column_names),
        "test": raw["test"].map(build_grpo, remove_columns=raw["test"].column_names),
    })

    # 两周项目不必全量跑，先做一个可控版本
    sft["train"] = sft["train"].shuffle(seed=42).select(range(min(5000, len(sft["train"]))))
    grpo["train"] = grpo["train"].shuffle(seed=42).select(range(min(3000, len(grpo["train"]))))
    grpo["test"] = grpo["test"].select(range(min(500, len(grpo["test"]))))

    sft.save_to_disk("data/gsm8k_sft")
    grpo.save_to_disk("data/gsm8k_grpo")

if __name__ == "__main__":
    main()