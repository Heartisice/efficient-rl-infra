"""Minimal GRPO / DAPO post-training loop with chunked logprobs & memory profiling."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable

from peft import LoraConfig, get_peft_model
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
import yaml

from src.kernels.fused_grpo_loss import HAS_TRITON, fused_grpo_loss, torch_grpo_loss
from src.profile_utils import StageProfiler
from src.rollout import DTYPE_MAP, RolloutBatch, RolloutConfig, RolloutEngine


@dataclass
class GRPOConfig:
    learning_rate: float = 1e-5
    group_size: int = 4
    batch_size: int = 2
    num_steps: int = 10
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    grad_accum_steps: int = 2
    logprob_chunk_size: int = 2
    max_grad_norm: float = 1.0
    loss_backend: str = "torch"  # "torch" or "triton"
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    checkpoint_dir: str = "checkpoints/run"
    output_dir: str = "outputs/run"
    save_every: int = 10

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "GRPOConfig":
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


def compute_group_advantages(
    rewards: torch.Tensor, group_size: int, eps: float = 1e-6
) -> torch.Tensor:
    """Compute group-relative normalized advantages: (r_i - mean_G) / (std_G + eps)."""
    assert rewards.ndim == 1, f"Expected 1D rewards tensor, got {rewards.shape}"
    assert rewards.numel() % group_size == 0, (
        f"Reward count {rewards.numel()} is not divisible by group_size {group_size}"
    )
    grouped = rewards.to(torch.float32).view(-1, group_size)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, unbiased=False, keepdim=True)
    return ((grouped - mean) / (std + eps)).reshape(-1)


def compute_chunked_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
    chunk_size: int,
) -> torch.Tensor:
    """Compute per-token completion logprobs in micro-batches to cap peak logit VRAM.

    Instead of materializing `[B * G, L, V]` float32 logits across all group samples
    simultaneously, slices `[chunk_size, L]` at a time and immediately gathers target
    token log-probabilities via fused cross-entropy.
    """
    assert chunk_size >= 1, "logprob_chunk_size must be >= 1"
    total_rows, total_len = input_ids.shape
    comp_len = total_len - prompt_len
    assert comp_len > 0, f"Expected completion tokens > 0, got total_len={total_len}, prompt_len={prompt_len}"

    chunks: list[torch.Tensor] = []
    for start in range(0, total_rows, chunk_size):
        end = min(start + chunk_size, total_rows)
        ids_slice = input_ids[start:end]
        mask_slice = attention_mask[start:end]

        logits = model(input_ids=ids_slice, attention_mask=mask_slice, use_cache=False).logits
        comp_logits = logits[:, prompt_len - 1 : total_len - 1, :]
        targets = ids_slice[:, prompt_len:total_len]

        flat_nll = F.cross_entropy(
            comp_logits.reshape(-1, comp_logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        )
        chunks.append(-flat_nll.view(end - start, comp_len))

    return torch.cat(chunks, dim=0)


def default_rule_reward_fn(prompts: list[str], completions: list[str], group_size: int) -> torch.Tensor:
    """Deterministic verifiable format + non-degenerate length reward for RLVR smoke runs."""
    assert len(completions) == len(prompts) * group_size
    scores: list[float] = []
    for text in completions:
        score = 0.0
        if "<answer>" in text and "</answer>" in text:
            score += 1.0
        stripped = text.strip()
        if 8 <= len(stripped) <= 512:
            score += 0.25
        scores.append(score)
    return torch.tensor(scores, dtype=torch.float32)


class GRPOTrainer:
    """Single-GPU memory-efficient GRPO / DAPO post-training loop."""

    def __init__(
        self,
        rollout_cfg: RolloutConfig,
        grpo_cfg: GRPOConfig,
        reward_fn: Callable[[list[str], list[str], int], torch.Tensor] = default_rule_reward_fn,
    ) -> None:
        assert rollout_cfg.group_size == grpo_cfg.group_size, (
            "rollout.group_size and grpo.group_size must match"
        )
        if grpo_cfg.loss_backend == "triton":
            assert HAS_TRITON and torch.cuda.is_available(), (
                "loss_backend='triton' requires CUDA and triton installed"
            )

        self.rollout_cfg = rollout_cfg
        self.grpo_cfg = grpo_cfg
        self.reward_fn = reward_fn
        self.profiler = StageProfiler(enabled=True)

        self.rollout_engine = RolloutEngine(rollout_cfg, profiler=self.profiler)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch_dtype = DTYPE_MAP[rollout_cfg.dtype] if device == "cuda" else torch.float32

        if self.rollout_engine.hf_model is not None:
            self.policy_model = self.rollout_engine.hf_model
        else:
            self.policy_model = AutoModelForCausalLM.from_pretrained(
                rollout_cfg.model_name_or_path,
                cache_dir=rollout_cfg.cache_dir,
                torch_dtype=torch_dtype,
            ).to(device)

        if grpo_cfg.use_lora:
            lora_cfg = LoraConfig(
                r=grpo_cfg.lora_r,
                lora_alpha=grpo_cfg.lora_alpha,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type="CAUSAL_LM",
            )
            self.policy_model = get_peft_model(self.policy_model, lora_cfg)
            self.ref_model = None
        else:
            self.ref_model = copy.deepcopy(self.policy_model).eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)

        self.optimizer = torch.optim.AdamW(
            [p for p in self.policy_model.parameters() if p.requires_grad],
            lr=grpo_cfg.learning_rate,
        )

    @torch.no_grad()
    def _compute_ref_logprobs(self, batch: RolloutBatch) -> torch.Tensor:
        if self.grpo_cfg.use_lora:
            with self.policy_model.disable_adapter():
                return compute_chunked_logprobs(
                    self.policy_model,
                    batch.input_ids,
                    batch.attention_mask,
                    batch.prompt_len,
                    self.grpo_cfg.logprob_chunk_size,
                )
        assert self.ref_model is not None
        return compute_chunked_logprobs(
            self.ref_model,
            batch.input_ids,
            batch.attention_mask,
            batch.prompt_len,
            self.grpo_cfg.logprob_chunk_size,
        )

    def train_step(self, prompts: list[str], step_idx: int) -> dict[str, float]:
        self.policy_model.eval()
        batch = self.rollout_engine.generate(prompts, stage_name="rollout")
        device = batch.input_ids.device

        rewards = self.reward_fn(prompts, batch.completions, self.grpo_cfg.group_size).to(device)
        advantages = compute_group_advantages(rewards, self.grpo_cfg.group_size)

        with self.profiler.track("ref_and_old_logprobs", tokens=batch.num_generated_tokens):
            with torch.no_grad():
                old_logprobs = compute_chunked_logprobs(
                    self.policy_model,
                    batch.input_ids,
                    batch.attention_mask,
                    batch.prompt_len,
                    self.grpo_cfg.logprob_chunk_size,
                )
            ref_logprobs = self._compute_ref_logprobs(batch)

        self.policy_model.train()
        loss_fn = (
            fused_grpo_loss if self.grpo_cfg.loss_backend == "triton" else torch_grpo_loss
        )

        total_rows = batch.input_ids.shape[0]
        accum_steps = min(self.grpo_cfg.grad_accum_steps, total_rows)
        rows_per_micro = (total_rows + accum_steps - 1) // accum_steps

        total_loss_val = 0.0
        with self.profiler.track("policy_fwd_bwd", tokens=batch.num_generated_tokens):
            self.optimizer.zero_grad(set_to_none=True)
            for micro_idx, start in enumerate(range(0, total_rows, rows_per_micro)):
                end = min(start + rows_per_micro, total_rows)
                cur_logprobs = compute_chunked_logprobs(
                    self.policy_model,
                    batch.input_ids[start:end],
                    batch.attention_mask[start:end],
                    batch.prompt_len,
                    self.grpo_cfg.logprob_chunk_size,
                )
                loss = loss_fn(
                    cur_logprobs,
                    old_logprobs[start:end],
                    ref_logprobs[start:end],
                    advantages[start:end],
                    batch.completion_mask[start:end],
                    clip_eps=self.grpo_cfg.clip_eps,
                    kl_beta=self.grpo_cfg.kl_beta,
                )
                scaled_loss = loss * ((end - start) / total_rows)
                scaled_loss.backward()
                total_loss_val += float(scaled_loss.detach().item())

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    self.policy_model.parameters(), self.grpo_cfg.max_grad_norm
                ).item()
            )
            self.optimizer.step()

        if (step_idx + 1) % self.grpo_cfg.save_every == 0:
            ckpt_path = Path(self.grpo_cfg.checkpoint_dir) / f"step_{step_idx + 1}"
            ckpt_path.mkdir(parents=True, exist_ok=True)
            self.policy_model.save_pretrained(ckpt_path)

        return {
            "step": float(step_idx + 1),
            "loss": total_loss_val,
            "reward_mean": float(rewards.mean().item()),
            "grad_norm": grad_norm,
            "rollout_tok_per_s": batch.metrics.tokens_per_s,
            "peak_vram_mb": self.profiler.last().peak_mem_mb,
        }


def load_prompts(dataset_cfg: dict[str, Any], batch_size: int) -> list[str]:
    """Load prompt batch from configured JSONL/Parquet file or synthetic RLVR prompts."""
    prompt_file = dataset_cfg.get("prompt_file")
    if prompt_file:
        path = Path(prompt_file)
        assert path.exists(), f"Configured prompt_file does not exist: {path}"
        lines = [json.loads(line)["prompt"] for line in path.read_text().splitlines() if line.strip()]
        assert lines, f"No prompts found in {path}"
        return [lines[i % len(lines)] for i in range(batch_size)]

    template = dataset_cfg.get(
        "prompt_template",
        "Solve step by step and wrap final numeric result in <answer>...</answer>: What is {a} + {b}?",
    )
    return [template.format(a=17 + i * 3, b=29 + i * 5) for i in range(batch_size)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-GPU GRPO post-training loop.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Override checkpoint directory.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override metrics output directory.")
    parser.add_argument("--num-steps", type=int, default=None, help="Override number of training steps.")
    args = parser.parse_args()

    cfg_raw = yaml.safe_load(Path(args.config).read_text())
    rollout_cfg = RolloutConfig.from_dict(cfg_raw["rollout"])
    grpo_cfg = GRPOConfig.from_dict(cfg_raw["grpo"])
    dataset_cfg = cfg_raw.get("dataset", {})

    if args.checkpoint_dir is not None:
        grpo_cfg.checkpoint_dir = args.checkpoint_dir
    if args.output_dir is not None:
        grpo_cfg.output_dir = args.output_dir
    if args.num_steps is not None:
        grpo_cfg.num_steps = args.num_steps

    out_dir = Path(grpo_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trainer = GRPOTrainer(rollout_cfg, grpo_cfg)
    history: list[dict[str, float]] = []

    for step in range(grpo_cfg.num_steps):
        trainer.profiler.reset()
        prompts = load_prompts(dataset_cfg, grpo_cfg.batch_size)
        metrics = trainer.train_step(prompts, step)
        history.append(metrics)
        print(
            f"[Step {int(metrics['step'])}/{grpo_cfg.num_steps}] "
            f"loss={metrics['loss']:.4f} reward={metrics['reward_mean']:.3f} "
            f"rollout={metrics['rollout_tok_per_s']:.1f} tok/s "
            f"peak_vram={metrics['peak_vram_mb']:.1f} MB"
        )

    print("\n### Last Step Stage Breakdown\n")
    print(trainer.profiler.format_markdown_table())

    metrics_file = out_dir / "train_metrics.json"
    metrics_file.write_text(
        json.dumps(
            {"history": history, "last_step_stages": trainer.profiler.to_dicts()},
            indent=2,
        )
    )
    print(f"\nSaved metrics to {metrics_file}")


if __name__ == "__main__":
    main()
