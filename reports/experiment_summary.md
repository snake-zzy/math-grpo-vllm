# 实验总结

## 1. 实验设置

| 项目 | 设置 |
|---|---|
| Base Model | Qwen2.5-1.5B-Instruct |
| Training Hardware | AutoDL single vGPU-48GB |
| SFT Method | LoRA-SFT |
| RL Method | GRPO |
| Serving Framework | vLLM |

## 2. 数学推理评测结果

| Model | Accuracy | Format OK Rate | Extract Fail Rate | Avg Output Tokens |
|---|---:|---:|---:|---:|
| Base | 待填 | 待填 | 待填 | 待填 |
| SFT | 待填 | 待填 | 待填 | 待填 |
| SFT + GRPO | 待填 | 待填 | 待填 | 待填 |

## 3. vLLM 推理服务评测结果

| Model | Precision | Concurrency | Requests/s | Output tokens/s | TTFT p95 | TPOT p95 | Peak Memory |
|---|---|---:|---:|---:|---:|---:|---:|
| SFT + GRPO | BF16 | 1 | 待填 | 待填 | 待填 | 待填 | 待填 |
| SFT + GRPO | BF16 | 4 | 待填 | 待填 | 待填 | 待填 | 待填 |
| SFT + GRPO | BF16 | 8 | 待填 | 待填 | 待填 | 待填 | 待填 |
| SFT + GRPO | BNB4 | 8 | 待填 | 待填 | 待填 | 待填 | 待填 |

## 4. 结论

- SFT 主要用于提升模型输出格式稳定性。
- GRPO 用于优化答案正确性、格式合规性和输出长度。
- vLLM serving 用于验证模型在并发推理场景下的吞吐、延迟和显存表现。
- 后续可继续尝试更大模型、更复杂 reward function、更长上下文和更多量化方案。
