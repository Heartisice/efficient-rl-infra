# GEMINI.md — Efficient RL & Infra 研发规范

本仓库面向 **LLM Post-Training RL（GRPO / DAPO / RLVR）与单卡推理/训练基础设施优化**。所有算法实现、算子开发与评测脚本均须严格遵守以下准则：

## 1. 极简透明，直接暴露异常（Fail-Fast）
- **保持系统与算法代码极简、透明**，核心张量变换、Advantage 归一化、Logprobs 切片与 Triton Kernel 逻辑直观可读，避免多层过度抽象。
- **严禁编写冗余的 `try/except` 防御性样板代码**，禁止吞没异常、静默回退或仅打印警告后继续运行。
- 让维度不匹配、OOM、数值异常以及 **CUDA / Triton 编译与运行时报错堆栈**在发生处第一时间完整抛出，并通过显式 `assert` 校验前置张量形状与配置不变量。

## 2. 配置驱动，严禁硬编码路径
- **严禁在任何代码或 Notebook 中硬编码本地或云端机器路径**（如本地绝对路径或固定挂载死路径）。
- 所有模型权重目录、HuggingFace 缓存目录、数据集文件、输出目录与 Checkpoint 保存路径，**必须统一通过 `configs/*.yaml` 配置文件或 CLI 参数传入**，确保本地消费级显卡（如 RTX 5070 12GB）与云端算力（Colab / 服务器 A100/H100）零代码改动无缝切换。

## 3. 全链路显存与吞吐打点（Quantitative Profiling）
- **关键训练与推理阶段必须保留清晰的显存与耗时打点接口**（统一使用 `src/profile_utils.py` 中的 `StageProfiler`）。
- Rollout 采样、Reference / Old Logprobs 前向、Policy 前反向与自定义 Triton 算子均须记录峰值显存（`torch.cuda.max_memory_allocated`）、阶段耗时（Latency）与吞吐（`tokens/s`），确保每次优化均可输出可复现的定量对比数据。
