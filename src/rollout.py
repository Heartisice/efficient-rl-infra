"""Batch rollout sampling & Prefix Caching verification over vLLM and HuggingFace."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from src.profile_utils import StageMetrics, StageProfiler

DTYPE_MAP: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


@dataclass
class RolloutConfig:
    model_name_or_path: str
    backend: str = "hf"  # "hf" or "vllm"
    dtype: str = "bf16"
    group_size: int = 4
    max_prompt_len: int = 256
    max_new_tokens: int = 128
    temperature: float = 0.8
    top_p: float = 0.95
    enable_prefix_caching: bool = True
    gpu_memory_utilization: float = 0.75
    cache_dir: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RolloutConfig":
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


@dataclass
class RolloutBatch:
    prompts: list[str]
    completions: list[str]
    input_ids: torch.Tensor        # [B * G, P + C]
    attention_mask: torch.Tensor   # [B * G, P + C]
    completion_mask: torch.Tensor  # [B * G, C]
    prompt_len: int
    num_generated_tokens: int
    metrics: StageMetrics


def _expand_past_key_values(cache: DynamicCache, group_size: int) -> DynamicCache:
    """Expand prompt KV cache across `group_size` completions for HF prefix reuse."""
    expanded = DynamicCache()
    for layer_idx in range(len(cache)):
        k, v = cache[layer_idx]
        expanded.update(
            k.repeat_interleave(group_size, dim=0).contiguous(),
            v.repeat_interleave(group_size, dim=0).contiguous(),
            layer_idx,
        )
    return expanded


class RolloutEngine:
    """Unified rollout sampler supporting vLLM PagedAttention Prefix Caching and HF KV reuse."""

    def __init__(self, cfg: RolloutConfig, profiler: StageProfiler | None = None) -> None:
        assert cfg.backend in {"hf", "vllm"}, f"Unsupported backend: {cfg.backend}"
        assert cfg.group_size >= 1, "group_size must be >= 1"
        self.cfg = cfg
        self.profiler = profiler or StageProfiler(enabled=True)

        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.model_name_or_path,
            cache_dir=cfg.cache_dir,
            padding_side="left",
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.hf_model: AutoModelForCausalLM | None = None
        self.vllm_engine: Any = None

        if cfg.backend == "hf":
            torch_dtype = DTYPE_MAP[cfg.dtype]
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.hf_model = AutoModelForCausalLM.from_pretrained(
                cfg.model_name_or_path,
                cache_dir=cfg.cache_dir,
                torch_dtype=torch_dtype if device == "cuda" else torch.float32,
            ).to(device)
            self.hf_model.eval()
        else:
            from vllm import LLM

            self.vllm_engine = LLM(
                model=cfg.model_name_or_path,
                download_dir=cfg.cache_dir,
                dtype="bfloat16" if cfg.dtype in {"bf16", "bfloat16"} else cfg.dtype,
                enable_prefix_caching=cfg.enable_prefix_caching,
                gpu_memory_utilization=cfg.gpu_memory_utilization,
                max_model_len=cfg.max_prompt_len + cfg.max_new_tokens,
            )

    @torch.no_grad()
    def generate(self, prompts: list[str], stage_name: str = "rollout") -> RolloutBatch:
        assert prompts, "prompts list must be non-empty"
        if self.cfg.backend == "vllm":
            return self._generate_vllm(prompts, stage_name)
        return self._generate_hf(prompts, stage_name)

    def _generate_hf(self, prompts: list[str], stage_name: str) -> RolloutBatch:
        assert self.hf_model is not None
        device = next(self.hf_model.parameters()).device
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.cfg.max_prompt_len,
        ).to(device)

        prompt_ids = enc["input_ids"]
        prompt_mask = enc["attention_mask"]
        prompt_len = prompt_ids.shape[1]

        with self.profiler.track(stage_name) as token_box:
            if self.cfg.enable_prefix_caching and self.cfg.group_size > 1:
                prefill_cache = DynamicCache()
                prefill_out = self.hf_model(
                    input_ids=prompt_ids,
                    attention_mask=prompt_mask,
                    past_key_values=prefill_cache,
                    use_cache=True,
                )
                expanded_cache = _expand_past_key_values(
                    prefill_out.past_key_values, self.cfg.group_size
                )
                rep_ids = prompt_ids.repeat_interleave(self.cfg.group_size, dim=0)
                rep_mask = prompt_mask.repeat_interleave(self.cfg.group_size, dim=0)
                sequences = self.hf_model.generate(
                    input_ids=rep_ids,
                    attention_mask=rep_mask,
                    past_key_values=expanded_cache,
                    max_new_tokens=self.cfg.max_new_tokens,
                    do_sample=self.cfg.temperature > 0.0,
                    temperature=self.cfg.temperature,
                    top_p=self.cfg.top_p,
                    pad_token_id=self.tokenizer.pad_token_id,
                    use_cache=True,
                )
            else:
                rep_ids = prompt_ids.repeat_interleave(self.cfg.group_size, dim=0)
                rep_mask = prompt_mask.repeat_interleave(self.cfg.group_size, dim=0)
                sequences = self.hf_model.generate(
                    input_ids=rep_ids,
                    attention_mask=rep_mask,
                    max_new_tokens=self.cfg.max_new_tokens,
                    do_sample=self.cfg.temperature > 0.0,
                    temperature=self.cfg.temperature,
                    top_p=self.cfg.top_p,
                    pad_token_id=self.tokenizer.pad_token_id,
                    use_cache=True,
                )

            completion_ids = sequences[:, prompt_len:]
            comp_mask = (completion_ids != self.tokenizer.pad_token_id).to(torch.float32)
            if comp_mask.sum().item() == 0:
                comp_mask = torch.ones_like(completion_ids, dtype=torch.float32)
            num_tokens = int(comp_mask.sum().item())
            token_box[0] = num_tokens

        full_mask = torch.cat(
            [
                prompt_mask.repeat_interleave(self.cfg.group_size, dim=0),
                comp_mask.to(prompt_mask.dtype),
            ],
            dim=1,
        )
        completions = self.tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
        return RolloutBatch(
            prompts=prompts,
            completions=completions,
            input_ids=sequences,
            attention_mask=full_mask,
            completion_mask=comp_mask,
            prompt_len=prompt_len,
            num_generated_tokens=num_tokens,
            metrics=self.profiler.last(),
        )

    def _generate_vllm(self, prompts: list[str], stage_name: str) -> RolloutBatch:
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            n=self.cfg.group_size,
            temperature=self.cfg.temperature,
            top_p=self.cfg.top_p,
            max_tokens=self.cfg.max_new_tokens,
        )

        with self.profiler.track(stage_name) as token_box:
            outputs = self.vllm_engine.generate(prompts, sampling_params, use_tqdm=False)
            num_tokens = sum(
                len(choice.token_ids) for req in outputs for choice in req.outputs
            )
            token_box[0] = num_tokens

        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.cfg.max_prompt_len,
        )
        prompt_ids = enc["input_ids"].repeat_interleave(self.cfg.group_size, dim=0)
        prompt_mask = enc["attention_mask"].repeat_interleave(self.cfg.group_size, dim=0)
        prompt_len = prompt_ids.shape[1]

        completions: list[str] = []
        comp_token_rows: list[list[int]] = []
        max_comp_len = 1
        for req in outputs:
            for choice in req.outputs:
                completions.append(choice.text)
                ids = list(choice.token_ids)
                comp_token_rows.append(ids)
                if len(ids) > max_comp_len:
                    max_comp_len = len(ids)

        pad_id = self.tokenizer.pad_token_id
        n_rows = len(comp_token_rows)
        comp_tensor = torch.full((n_rows, max_comp_len), pad_id, dtype=torch.long)
        comp_mask = torch.zeros((n_rows, max_comp_len), dtype=torch.float32)
        for idx, row in enumerate(comp_token_rows):
            if row:
                comp_tensor[idx, : len(row)] = torch.tensor(row, dtype=torch.long)
                comp_mask[idx, : len(row)] = 1.0

        device = "cuda" if torch.cuda.is_available() else "cpu"
        full_ids = torch.cat([prompt_ids, comp_tensor], dim=1).to(device)
        full_mask = torch.cat([prompt_mask, comp_mask.to(prompt_mask.dtype)], dim=1).to(device)
        return RolloutBatch(
            prompts=prompts,
            completions=completions,
            input_ids=full_ids,
            attention_mask=full_mask,
            completion_mask=comp_mask.to(device),
            prompt_len=prompt_len,
            num_generated_tokens=num_tokens,
            metrics=self.profiler.last(),
        )
