# 小模型数学推理的 SFT/GRPO 后训练与 vLLM 推理服务评测

本项目基于 Qwen2.5-1.5B-Instruct 构建数学推理后训练流程，包含 LoRA-SFT、GRPO 后训练、数学推理评测，以及基于 vLLM 的推理服务部署与吞吐/延迟评测。

## 项目目标

- 使用 LoRA-SFT 提升模型在数学推理任务中的输出格式稳定性。
- 使用 GRPO 对小模型进行后训练，比较 Base、SFT、GRPO 的准确率、格式合规率和答案抽取失败率。
- 将训练后的模型部署到 vLLM，评估不同并发、输入长度、输出长度和量化方案下的推理性能。
- 分析训练收益与推理服务成本之间的 trade-off。

## 技术栈

- Python
- PyTorch
- Hugging Face Transformers
- PEFT / LoRA
- TRL / GRPOTrainer
- vLLM
- BitsAndBytes
- AutoDL single vGPU-48GB

## 项目结构

```text
scripts/      训练、评测、模型合并、vLLM serving 和 benchmark 脚本
results/      精简后的实验结果、评测表格和 benchmark 结果
reports/      实验总结与结果分析

以下目录因文件较大，未上传到 GitHub：
data/         原始数据或处理后的训练数据
models/       合并后的模型权重
outputs/      训练 checkpoint 和 LoRA adapter
logs/         原始训练日志

## 训练流程
1. 准备 GSM8K 风格数学推理数据
2. 评测 Qwen2.5-1.5B-Instruct baseline
3. 进行 LoRA-SFT
4. 合并 SFT LoRA
5. 基于 SFT 模型进行 GRPO 后训练
6. 合并 GRPO LoRA
7. 对比 Base / SFT / GRPO 的数学推理效果
8. 使用 vLLM 部署模型并进行吞吐、延迟和显存评测
评测指标
数学推理效果
Accuracy
Format OK Rate
Answer Extract Fail Rate
Average Output Tokens
推理服务性能
Requests/s
Output tokens/s
Total tokens/s
TTFT p50/p95/p99
TPOT p50/p95/p99
E2E latency p50/p95/p99
Peak GPU memory
KV cache usage
当前结果

请见 results/ 和 reports/experiment_summary.md。

说明

模型权重、原始数据和完整 checkpoint 未包含在本仓库中。如需复现实验，可按照 scripts/ 中的脚本重新运行。
