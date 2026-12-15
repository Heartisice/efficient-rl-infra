"""Fused Clipped Surrogate + k3 KL GRPO loss in Triton vs PyTorch baseline.

Fuses token-level importance ratio, PPO/GRPO clipping, and Schulman k3 KL penalty
into single-pass elementwise Triton forward/backward kernels to avoid materializing
multiple [B*G, T] intermediate activation tensors in HBM.
"""

from __future__ import annotations

import importlib.util

import torch

from src.profile_utils import StageProfiler

HAS_TRITON = importlib.util.find_spec("triton") is not None

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _fused_grpo_fwd_kernel(
        logp_ptr,
        old_logp_ptr,
        ref_logp_ptr,
        adv_ptr,
        mask_ptr,
        loss_ptr,
        n_elements: int,
        seq_len: int,
        clip_eps: float,
        kl_beta: float,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = offs < n_elements

        m = tl.load(mask_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        logp = tl.load(logp_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        old_logp = tl.load(old_logp_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        ref_logp = tl.load(ref_logp_ptr + offs, mask=valid, other=0.0).to(tl.float32)

        row_idx = offs // seq_len
        adv = tl.load(adv_ptr + row_idx, mask=valid, other=0.0).to(tl.float32)

        ratio = tl.exp(logp - old_logp)
        clipped_ratio = tl.minimum(tl.maximum(ratio, 1.0 - clip_eps), 1.0 + clip_eps)
        surr1 = ratio * adv
        surr2 = clipped_ratio * adv
        pg_loss = -tl.minimum(surr1, surr2)

        log_diff = ref_logp - logp
        kl = tl.exp(log_diff) - log_diff - 1.0

        token_loss = (pg_loss + kl_beta * kl) * m
        tl.store(loss_ptr + offs, token_loss, mask=valid)

    @triton.jit
    def _fused_grpo_bwd_kernel(
        logp_ptr,
        old_logp_ptr,
        ref_logp_ptr,
        adv_ptr,
        mask_ptr,
        grad_logp_ptr,
        inv_denom: float,
        n_elements: int,
        seq_len: int,
        clip_eps: float,
        kl_beta: float,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = offs < n_elements

        m = tl.load(mask_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        logp = tl.load(logp_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        old_logp = tl.load(old_logp_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        ref_logp = tl.load(ref_logp_ptr + offs, mask=valid, other=0.0).to(tl.float32)

        row_idx = offs // seq_len
        adv = tl.load(adv_ptr + row_idx, mask=valid, other=0.0).to(tl.float32)

        ratio = tl.exp(logp - old_logp)
        unclipped = ((adv >= 0.0) & (ratio <= 1.0 + clip_eps)) | (
            (adv < 0.0) & (ratio >= 1.0 - clip_eps)
        )
        d_pg = tl.where(unclipped, -ratio * adv, 0.0)
        d_kl = kl_beta * (1.0 - tl.exp(ref_logp - logp))

        grad = (d_pg + d_kl) * m * inv_denom
        tl.store(grad_logp_ptr + offs, grad, mask=valid)


class _FusedGRPOLossAutograd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logprobs: torch.Tensor,
        old_logprobs: torch.Tensor,
        ref_logprobs: torch.Tensor,
        advantages: torch.Tensor,
        mask: torch.Tensor,
        clip_eps: float,
        kl_beta: float,
    ) -> torch.Tensor:
        assert HAS_TRITON, "Triton is not installed in the current environment."
        assert logprobs.is_cuda, "Triton fused_grpo_loss requires CUDA tensors."

        logp_c = logprobs.contiguous()
        old_c = old_logprobs.contiguous()
        ref_c = ref_logprobs.contiguous()
        adv_c = advantages.contiguous()
        mask_c = mask.contiguous()

        n_elements = logp_c.numel()
        seq_len = logp_c.shape[1]
        token_loss = torch.empty_like(logp_c, dtype=torch.float32)

        block_size = 1024
        grid = ((n_elements + block_size - 1) // block_size,)
        _fused_grpo_fwd_kernel[grid](
            logp_c,
            old_c,
            ref_c,
            adv_c,
            mask_c,
            token_loss,
            n_elements=n_elements,
            seq_len=seq_len,
            clip_eps=clip_eps,
            kl_beta=kl_beta,
            BLOCK_SIZE=block_size,
        )

        denom = mask_c.sum().clamp_min(1.0).to(torch.float32)
        ctx.save_for_backward(logp_c, old_c, ref_c, adv_c, mask_c, denom)
        ctx.clip_eps = clip_eps
        ctx.kl_beta = kl_beta
        return token_loss.sum() / denom

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        logp_c, old_c, ref_c, adv_c, mask_c, denom = ctx.saved_tensors
        n_elements = logp_c.numel()
        seq_len = logp_c.shape[1]
        grad_logp = torch.empty_like(logp_c, dtype=torch.float32)

        inv_denom = float((grad_output.to(torch.float32) / denom).item())
        block_size = 1024
        grid = ((n_elements + block_size - 1) // block_size,)
        _fused_grpo_bwd_kernel[grid](
            logp_c,
            old_c,
            ref_c,
            adv_c,
            mask_c,
            grad_logp,
            inv_denom=inv_denom,
            n_elements=n_elements,
            seq_len=seq_len,
            clip_eps=ctx.clip_eps,
            kl_beta=ctx.kl_beta,
            BLOCK_SIZE=block_size,
        )
        return grad_logp.to(logp_c.dtype), None, None, None, None, None, None


def _validate_inputs(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
) -> None:
    assert logprobs.ndim == 2, f"Expected [N, T] logprobs, got {logprobs.shape}"
    assert old_logprobs.shape == logprobs.shape, "old_logprobs shape mismatch"
    assert ref_logprobs.shape == logprobs.shape, "ref_logprobs shape mismatch"
    assert mask.shape == logprobs.shape, "mask shape mismatch"
    assert advantages.shape == (logprobs.shape[0],), (
        f"Expected [N] advantages matching batch {logprobs.shape[0]}, got {advantages.shape}"
    )


def torch_grpo_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> torch.Tensor:
    """Reference PyTorch GRPO clipped surrogate + k3 KL objective."""
    _validate_inputs(logprobs, old_logprobs, ref_logprobs, advantages, mask)

    adv = advantages.unsqueeze(-1).to(torch.float32)
    logp = logprobs.to(torch.float32)
    old_logp = old_logprobs.to(torch.float32)
    ref_logp = ref_logprobs.to(torch.float32)
    mask_f = mask.to(torch.float32)

    ratio = torch.exp(logp - old_logp)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = -torch.minimum(ratio * adv, clipped_ratio * adv)

    log_diff = ref_logp - logp
    kl = torch.exp(log_diff) - log_diff - 1.0

    denom = mask_f.sum().clamp_min(1.0)
    return ((pg_loss + kl_beta * kl) * mask_f).sum() / denom


def fused_grpo_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> torch.Tensor:
    """Triton-fused GRPO clipped surrogate + k3 KL objective."""
    _validate_inputs(logprobs, old_logprobs, ref_logprobs, advantages, mask)
    return _FusedGRPOLossAutograd.apply(
        logprobs, old_logprobs, ref_logprobs, advantages, mask, clip_eps, kl_beta
    )


def compare_grpo_loss_backends(
    batch_group_size: int = 64,
    seq_len: int = 1024,
    iters: int = 50,
    device: str = "cuda",
) -> str:
    """Micro-benchmark PyTorch native vs Triton fused GRPO loss (fwd + bwd)."""
    assert device == "cuda" and torch.cuda.is_available(), (
        "compare_grpo_loss_backends requires an active CUDA GPU."
    )
    torch.manual_seed(42)
    base_logp = torch.randn(batch_group_size, seq_len, device=device, dtype=torch.bfloat16)
    old_logp = base_logp.detach() + 0.05 * torch.randn_like(base_logp)
    ref_logp = base_logp.detach() + 0.10 * torch.randn_like(base_logp)
    advantages = torch.randn(batch_group_size, device=device, dtype=torch.float32)
    mask = torch.ones(batch_group_size, seq_len, device=device, dtype=torch.float32)

    profiler = StageProfiler(enabled=True)
    total_tokens = batch_group_size * seq_len * iters

    for name, fn in (("pytorch_grpo_loss", torch_grpo_loss), ("triton_fused_grpo_loss", fused_grpo_loss)):
        for _ in range(5):
            x = base_logp.detach().clone().requires_grad_(True)
            loss = fn(x, old_logp, ref_logp, advantages, mask)
            loss.backward()

        with profiler.track(name, tokens=total_tokens):
            for _ in range(iters):
                x = base_logp.detach().clone().requires_grad_(True)
                loss = fn(x, old_logp, ref_logp, advantages, mask)
                loss.backward()

    return profiler.format_markdown_table()
