# efficient-rl-infra

**Single-GPU efficient GRPO post-training, rollout profiling, and custom Triton kernels.**

---

## 1. 项目动机（Motivation）

在面向推理能力强化的 LLM Post-Training（如 **RLVR / GRPO / DAPO**）中，每个 Prompt 需并行采样 $G$ 条轨迹（Group Rollout），并在同一训练步中完成在线采样、Reference / Old Policy 对数概率计算与 Clipped Surrogate + KL 反向传播。在**单卡资源受限场景**（例如本地 12GB 显存显卡做算法验证，或单张 A100 40GB/80GB 跑 3B/7B 实验）下，主要面临三大系统瓶颈：

1. **Group Rollout 阶段的重复 Prefill 与 KV Cache 开销**：同一 Prompt 生成 $G$ 条回答时，若未开启 Prefix Caching，System Prompt 与问题前缀会被重复计算并冗余占用显存。
2. **长上下文 Logits 峰值显存爆炸**：直接对 `[B * G, T, V]`（词表 $V \approx 152\text{k}$）物化完整 Float32 Logits 会瞬间耗尽显存。通过 **Chunked Logprobs** 按微批切片并在算子内即时完成 Cross-Entropy Gather，可将峰值 Logits 显存降低数倍。
3. **逐元素 RL Loss 访存带宽浪费**：原生 PyTorch 计算 Importance Ratio、Clipped Surrogate 与 Schulman $k_3$ KL Penalty 会反复读写多份 `[B * G, T]` 中间激活张量；使用 **自定义 Triton Fused Kernel** 单次遍历 HBM 即可融合前反向计算，同时配合 **PEFT LoRA 适配器开关复用底座权重作为 Reference Model**，显著压缩常驻显存。

---

## 2. 系统架构（Architecture Placeholder）

> **[架构图占位 / Architecture Diagram Placeholder]** — 后续可替换为高清 SVG/PNG 架构与显存时间线图。

```mermaid
flowchart LR
    P["Prompt Batch (B)"] --> R["Rollout Engine (vLLM / HF Prefix Caching)"]
    R -->|"Trajectories (B x G)"| V["Verifiable Reward & Group Advantage"]
    R -->|"Chunked Forward"| L["Ref & Old Logprobs (LoRA Adapter Toggle)"]
    V --> K["Fused Triton GRPO Loss (Clipped Surrogate + k3 KL)"]
    L --> K
    K -->|"Grad Accum Step"| U["Policy Parameter Update"]
    R -.->|"StageProfiler"| M["Peak VRAM & tokens/s Metrics"]
    L -.->|"StageProfiler"| M
    K -.->|"StageProfiler"| M
```

---

## 3. 目录结构

```text
efficient-rl-infra/
├── configs/
│   ├── smoke_5070.yaml          # 本地 12GB 显存冒烟配置（0.5B、小 group_size、短上下文）
│   ├── train_l4.yaml            # Colab L4 (24GB) 适配配置（1.5B、LoRA/BF16、vLLM + Triton Loss）
│   └── train_a100.yaml          # Colab A100/H100 全量实验配置（3B/7B、LoRA/BF16、Triton Loss）
├── notebooks/
│   └── colab_runner.ipynb       # 一键挂载 Drive、git pull、运行实验并持久化断点与指标
├── scripts/
│   └── benchmark_rollout.py     # Prefix Caching 开关与多 Batch Size 吞吐/峰值显存基准测试
├── src/
│   ├── __init__.py
│   ├── grpo_trainer.py          # 极简 GRPO/DAPO 训练闭环（组内优势、Chunked Logprobs、梯度累积）
│   ├── profile_utils.py         # 峰值显存 max_memory_allocated、tokens/s 与分阶段耗时打点
│   ├── rollout.py               # vLLM / HuggingFace 批量采样与 Prefix Caching 验证模块
│   └── kernels/
│       ├── __init__.py
│       └── fused_grpo_loss.py   # 自定义 Triton 融合 GRPO Loss 算子与 PyTorch 原生对比基准
├── .gitignore
├── GEMINI.md                    # 研发规范（极简透明、Fail-Fast、零硬编码路径、强制打点）
├── README.md
└── requirements.txt
```

---

## 4. 快速开始

### 环境准备

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 按当前 CUDA / PyTorch 环境单独安装 vLLM（可选，用于高吞吐 PagedAttention Rollout）：
# pip install vllm
```

### 场景 A：本地 RTX 5070（12GB 显存）冒烟测试

```bash
# 1. 对比 Prefix Caching 开启/关闭与不同 Batch 下的 Rollout 吞吐与显存峰值
PYTHONPATH=. python3 scripts/benchmark_rollout.py \
  --config configs/smoke_5070.yaml \
  --batch-sizes 1 2 4

# 2. 启动 0.5B 模型单卡极简 GRPO 冒烟训练闭环
python3 -m src.grpo_trainer \
  --config configs/smoke_5070.yaml \
  --num-steps 5

# 3. 单独评测 PyTorch 原生 vs Triton 融合 GRPO Loss 算子延迟与显存
python3 -c "from src.kernels import compare_grpo_loss_backends; print(compare_grpo_loss_backends())"
```

### 场景 B：Colab A100 / H100 全量实验

直接打开 `notebooks/colab_runner.ipynb` 一键挂载 Google Drive 并启动，或在终端通过 CLI 指定挂载后的 Drive 目录：

```bash
# 1. vLLM Prefix Caching 吞吐基准评测
PYTHONPATH=. python3 scripts/benchmark_rollout.py \
  --config configs/train_a100.yaml \
  --batch-sizes 1 2 4 8 16

# 2. 启动 3B/7B LoRA + BF16 + Triton Fused Loss 全量 GRPO 训练（断点与指标写入指定目录）
python3 -m src.grpo_trainer \
  --config configs/train_a100.yaml \
  --checkpoint-dir "$DRIVE_CKPT_DIR" \
  --output-dir "$DRIVE_OUT_DIR"
```

---

## 5. Profiling 定量对比表格模板

### 5.1 Rollout 采样基准（Prefix Caching ON vs OFF）

| GPU / Model | Backend | Prefix Caching | Batch Size ($B$) | Group Size ($G$) | Latency (s) | Throughput (tok/s) | Peak VRAM (MB) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| RTX 5070 (12GB) / Qwen2.5-0.5B | HF | OFF | 4 | 4 | _TBD_ | _TBD_ | _TBD_ |
| RTX 5070 (12GB) / Qwen2.5-0.5B | HF | **ON** | 4 | 4 | _TBD_ | _TBD_ | _TBD_ |
| A100 (40GB) / Qwen2.5-3B | vLLM | OFF | 8 | 8 | _TBD_ | _TBD_ | _TBD_ |
| A100 (40GB) / Qwen2.5-3B | vLLM | **ON** | 8 | 8 | _TBD_ | _TBD_ | _TBD_ |

### 5.2 训练阶段显存优化与 Triton 融合算子对比

| Configuration / Optimization | Seq Len ($P+C$) | Batch $\times$ Group | `policy_fwd_bwd` Latency (s) | Peak VRAM (MB) | Speedup / VRAM Saved |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Full Logits + PyTorch GRPO Loss (Baseline) | 2048 | $8 \times 8$ | _TBD_ | _TBD_ | 1.00x / 0% |
| + Chunked Logprobs (`chunk_size=8`) | 2048 | $8 \times 8$ | _TBD_ | _TBD_ | _TBD_ |
| + LoRA Ref Toggle + **Triton Fused GRPO Loss** | 2048 | $8 \times 8$ | _TBD_ | _TBD_ | _TBD_ |
