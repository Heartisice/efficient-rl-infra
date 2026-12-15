"""Benchmark rollout throughput (tokens/s) and peak VRAM across Prefix Caching & batch sizes."""

from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path

import torch
import yaml

from src.profile_utils import StageProfiler
from src.rollout import RolloutConfig, RolloutEngine


def build_shared_prefix_prompts(batch_size: int) -> list[str]:
    """Build RLVR prompts sharing a common system/instruction prefix to exercise Prefix Caching."""
    shared_prefix = (
        "You are a mathematical reasoning assistant trained with Reinforcement Learning "
        "from Verifiable Rewards (RLVR). Follow these rules strictly:\n"
        "1. Decompose the problem into explicit algebraic steps.\n"
        "2. Verify arithmetic intermediate values before concluding.\n"
        "3. Wrap your final numeric answer inside <answer>...</answer> tags.\n\n"
    )
    return [
        f"{shared_prefix}Problem #{idx + 1}: Evaluate ({19 + idx} * {13 + 2 * idx}) - {7 * idx}."
        for idx in range(batch_size)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Rollout throughput and peak VRAM with Prefix Caching ON vs OFF."
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Prompt batch sizes to sweep.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["hf", "vllm"],
        help="Optional override for rollout backend.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Optional JSON file path to save benchmark summary.",
    )
    args = parser.parse_args()

    cfg_raw = yaml.safe_load(Path(args.config).read_text())
    base_cfg = RolloutConfig.from_dict(cfg_raw["rollout"])
    if args.backend is not None:
        base_cfg.backend = args.backend

    rows: list[dict[str, float | int | str | bool]] = []

    for prefix_cache in (False, True):
        cfg = copy.deepcopy(base_cfg)
        cfg.enable_prefix_caching = prefix_cache
        profiler = StageProfiler(enabled=True)
        engine = RolloutEngine(cfg, profiler=profiler)

        # Warmup pass
        _ = engine.generate(build_shared_prefix_prompts(1), stage_name="warmup")
        profiler.reset()

        for bs in args.batch_sizes:
            prompts = build_shared_prefix_prompts(bs)
            stage_label = f"{cfg.backend}_pc{int(prefix_cache)}_bs{bs}"
            batch = engine.generate(prompts, stage_name=stage_label)
            m = batch.metrics
            rows.append(
                {
                    "backend": cfg.backend,
                    "prefix_caching": prefix_cache,
                    "batch_size": bs,
                    "group_size": cfg.group_size,
                    "tokens": m.tokens,
                    "latency_s": round(m.elapsed_s, 4),
                    "tokens_per_s": round(m.tokens_per_s, 2),
                    "peak_vram_mb": round(m.peak_mem_mb, 1),
                }
            )

        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(
        "| Backend | Prefix Caching | Batch Size | Group Size | Tokens | Latency (s) | Throughput (tok/s) | Peak VRAM (MB) |"
    )
    print("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        pc_str = "ON" if r["prefix_caching"] else "OFF"
        print(
            f"| {r['backend']} | {pc_str} | {r['batch_size']} | {r['group_size']} | "
            f"{r['tokens']} | {r['latency_s']:.4f} | {r['tokens_per_s']:.1f} | {r['peak_vram_mb']:.1f} |"
        )

    out_path = Path(
        args.output_path
        if args.output_path is not None
        else Path(cfg_raw.get("grpo", {}).get("output_dir", "outputs")) / "rollout_benchmark.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2))
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
