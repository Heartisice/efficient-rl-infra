# RL & Infra 实验笔记与论文演进路线图

> 本文档作为跨设备（本地 IDE / 多台电脑 Antigravity / Colab `agy`）的共享上下文记忆，浓缩记录云端工作流规范、当前 GRPO 代码原理与实现细节、首轮 L4 50 步实验定量复盘，以及面向论文发表的 4 阶段演进计划。

---

## 1. 跨端实验工作流（Local + GitHub + Colab Pro+ + Drive + SwanLab）

### 1.1 四端职责与数据边界
- **GitHub（唯一代码真相源）**：只存源码（`src/`、`scripts/`）、配置文件（`configs/*.yaml`）、启动器（`notebooks/`）与研发笔记（`docs/`）。严禁提交模型权重、缓存或明文 Token。
- **Google Drive（持久化实验产物库）**：挂载后每次运行按 `YYYYMMDD_HHMMSS_<tag>` 生成唯一 `RUN_ID`，落盘至 `MyDrive/efficient-rl-infra-runs/<RUN_ID>/{checkpoints,outputs}`，并保存当次 `config_snapshot.yaml`，彻底避免覆盖历史结果。
- **Colab Pro+（按需租用的云端 GPU 算力 + `agy` CLI）**：`/content` 磁盘在实例回收后即清空。日常开发选 **L4 (24GB)**（省计算单元，配 `configs/train_l4.yaml`）；全量压测选 **A100 (40GB/80GB)**（配 `configs/train_a100.yaml`）。
- **SwanLab（手机实时看板）**：通过 Colab Secrets 读取 `SWANLAB_API_KEY`，实验名与 `RUN_ID` 一一对应，支持手机直连实时监控训练与系统指标。

### 1.2 日常操作检查清单（SOP）
1. **启动前**：Colab 切换运行时到 `L4` 或 `A100` $\rightarrow$ 挂载 Drive $\rightarrow$ `git pull` 最新代码（在 Colab `agy` 网页终端粘贴文本使用 `Ctrl + Shift + V`）。
2. **退出前（防丢代码 & 防后台扣费）**：
   - 若在 Colab 改过源码：通过 Secrets 中的 `GITHUB_TOKEN` 执行 `git commit & git push`（确保 remote URL 不残留明文 Token），回到本地执行 `git pull`。
   - 若改过网页端 Notebook 单元格：点击 `文件 -> 在云端硬盘/GitHub 中保存副本`。
   - **彻底关机**：点击 `代码执行程序 -> 断开连接并删除运行时`（仅关闭浏览器标签页不会停止 Colab Pro+ 后台计费）。

---

## 2. 当前代码原理与架构拆解

### 2.1 GRPO 核心数学目标
GRPO 移除传统 PPO 的 Critic 价值网络，对每个 Prompt 采样一组 $G$ 条回答 $\{o_1, \dots, o_G\}$，以组内相对得分作为基线：

1. **组内标准化优势（Group Relative Advantage）**：
   $$A_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G) + \epsilon}$$
2. **重要性采样与裁剪（Clipped Surrogate Objective）**：令 $\rho_{i,t} = \exp(\log \pi_\theta(o_{i,t}) - \log \pi_{\text{old}}(o_{i,t}))$，
   $$\mathcal{L}_{\text{PG}}(\theta) = -\min\Big(\rho_{i,t} A_i,\; \operatorname{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon) A_i\Big)$$
3. **Schulman $k_3$ 无偏 KL 惩罚**：令 $\Delta_{i,t} = \log \pi_{\text{ref}}(o_{i,t}) - \log \pi_\theta(o_{i,t})$，
   $$\mathbb{D}_{\text{KL}} = \exp(\Delta_{i,t}) - \Delta_{i,t} - 1$$

总损失为有效生成区间（`completion_mask == 1`）上 $\mathcal{L}_{\text{PG}} + \beta \mathbb{D}_{\text{KL}}$ 的掩码均值。

### 2.2 三大已实现的单卡 Infra 优化
| 模块 | 代码位置 | 解决的系统瓶颈 |
| :--- | :--- | :--- |
| **Prefix Caching** | `src/rollout.py` | 同一道题采样 $G$ 条轨迹时复用共享 Prompt KV Cache（vLLM PagedAttention / HF `DynamicCache` 广播），消除 $G-1$ 次重复 Prefill。 |
| **Chunked Logprobs + LoRA Ref 开关** | `src/grpo_trainer.py` | 微批切片并通过 `F.cross_entropy` 即时提取目标词 logprob，避免物化 `[B*G, T, 152000]` 巨型 Float32 Logits；用 `disable_adapter()` 零额外显存复用底座充当 Reference 模型。 |
| **Fused Triton GRPO Loss** | `src/kernels/fused_grpo_loss.py` | 手写前向与解析梯度反向 Triton Kernel，单次遍历 HBM 融合计算比率、裁剪与 $k_3$ KL，消除原生 PyTorch 多次逐元素读写与中间激活张量。 |

### 2.3 当前极简骨架留待补齐的 3 个算法/系统简化点
1. **单轮更新（`ppo_epochs = 1`）**：当前每批采样仅执行 1 次 `optimizer.step()`，首次前向中 $\pi_\theta = \pi_{\text{old}}$（即 $\rho_{i,t} = 1$），尚未对同一批轨迹做多轮内循环更新以真正激活 Clipping。
2. **vLLM 与训练策略尚未在线同步权重**：`backend="vllm"` 时，vLLM 实例与 HF LoRA 训练实例各自持有权重，`optimizer.step()` 后尚未每步把最新 LoRA 权重热同步回 vLLM。
3. **合成算术题与格式奖励占位**：`default_rule_reward_fn` 目前仅校验 `<answer>...</answer>` 标签与长度（满分 `1.25`），尚未校验算术真值或接入标准推理数据集。

---

## 3. 首轮 Colab L4 实测数据复盘（Qwen2.5-1.5B, BF16, 50 Steps）

### 3.1 关键定量剖面（Step 50 稳态，1035 Tokens）
- **`rollout`（vLLM 解码生成）**：`3.47s`（`298.3 tok/s`，**占整步耗时 74.1%**）——证实自回归解码是 RL 训练头号耗时瓶颈。
- **`ref_and_old_logprobs`（并行前向 × 2）**：`0.52s`（`1972.9 tok/s`，占 `11.2%`）。
- **`policy_fwd_bwd`（前向 + Triton Loss + 反向）**：第 1 步因 Triton JIT 编译耗时 `2.36s`，稳态降至 **`0.69s`**（`1510.8 tok/s`，占 `14.6%`）；PyTorch 侧峰值显存 `6921.7 MB`（叠加上 vLLM `0.35` 显存池约 `7.9 GB`，总占用约 `14.5 GB / 22.5 GB`）。

### 3.2 从实验 JSON 中挖掘出的三大核心现象
1. **满分组零梯度坍缩（印证 DAPO Dynamic Sampling 动机）**：
   在 Step 7、21、22、37 中，`reward_mean` 达到满分 `1.25`（8 条轨迹全满分），组内标准差为 `0` 导致 $A_i \equiv 0$，`grad_norm` 从常规的 `~0.28` 骤降至 `0.0006 ~ 0.001`（残余梯度仅来自微小 KL 项），同时因生成全部提前闭合结束，峰值显存下降约 `1.4 GB`（降至 `5460 ~ 5803 MB`）。
2. **Decode 访存受限与 Prefix Caching 生效前提**：
   `rollout_benchmark.json` 显示 `batch_size` 从 `1 -> 2 -> 4` 时，单次延迟几乎不变（`3.47s -> 3.69s`），吞吐从 `235 tok/s` 跃升至 `916 tok/s`（典型 Memory-Bandwidth Bound 特性）。当前基准脚本共享前缀仅 ~65 tokens（远短于 256 解码步），因此 Prefix Caching 仅带来 ~3% 延迟缩减；需在长上下文前缀（`1k~4k` tokens）下评测其真实收益。
3. **跨进程显存打点盲区（待修 Infra Bug）**：
   `rollout_benchmark.json` 中 `peak_vram_mb` 记录为 `0.0 ~ 0.1 MB`，原因是 vLLM 通过 `spawn` 子进程持有 GPU 显存，主进程 `torch.cuda.max_memory_allocated()` 无法观测子进程显存。后续应在 `StageProfiler` 中引入 NVML / `torch.cuda.mem_get_info()` 采集设备级全局显存。

---

## 4. 面向论文发表的 4 阶段路线图（单卡 Algorithm-System Co-Design）

> **核心定位**：避开多机多卡纯集群规模竞争，聚焦单卡可复现的 **RLVR Rollout 算法-系统协同优化**（`efficient-rl-infra` 承载底层高效训练与 Triton 算子，`rl-rollout` 承载采样调度与树/动态预算创新），以 **Accuracy (Pass@1) vs. Wall-Clock Time / Token Budget** 作为核心评估主线。

### 阶段 1：构建学术级可信 Baseline（第 1~2 周）
- [ ] 打通每步 `HF Policy LoRA -> vLLM` 在线权重热同步，闭合真 On-Policy 训练环。
- [ ] 接入 **Countdown** 与 **GSM8K / MATH-500** 数据集及精确数值答案校验器，编写独立 `Pass@1` 评测脚本。
- [ ] 支持 `ppo_epochs > 1` 多轮内循环更新与零方差组统计/动态过滤开关。
- [ ] 修复 `StageProfiler` 跨进程全局 GPU 显存采样。

### 阶段 2：瓶颈定量解剖（构建论文 Figure 1 Motivation，第 3~4 周）
- [ ] 在真实 GSM8K / Countdown 200 步训练中统计三大算力浪费占比：
  1. **长尾木桶轨迹（Straggler Rollouts）** 拖慢整批 Decode 的空转占比；
  2. **全对/全错零梯度组（Zero-Variance Groups）** 随训练推进的增长曲线；
  3. **同组思维链前缀重合度（CoT Prefix Overlap）** 与冗余 Token 比例。

### 阶段 3：在 `rl-rollout` 中落地核心创新（3 选 1 深挖，第 5~8 周）
- **候选方向 A（动态预算与早停投机调度）**：难度自适应动态分配组大小 $G(x)$ + 解码中途检测死循环/长尾废话轨迹早停回收 KV Cache + 动态组无偏优势估计。
- **候选方向 B（PagedAttention 中间 KV 复用树状分叉 Rollout）**：在高熵关键推理分叉点复用 vLLM 中间 KV Block 进行局部多分支采样，结合步骤级相对优势（Step-level Credit Assignment）与自定义 Triton 树掩码融合 Loss 算子。
- **候选方向 C（Fused Linear-GRPO Triton Kernel + 量化高速采样纠偏）**：将 LM Head 词表投影与 GRPO Loss 彻底融合消除分块 Logits 物化，并修正 FP8/INT8 量化 vLLM 采样与 BF16 训练之间的分布偏移。

### 阶段 4：消融实验与梯度投稿（第 9~12 周）
- [ ] L4 完成 `1.5B` 快速消融定型 $\rightarrow$ A100 跑完 `1.5B / 3B / 7B` 多数据集完整对比（Vanilla GRPO vs. DAPO vs. Ours）。
- [ ] 先投递顶会 **Workshop**（4 页短文，快速走通投稿与同行评审闭环），打磨后扩充投递 **ICLR / NeurIPS / ACL / EMNLP / MLSys** 正刊。
