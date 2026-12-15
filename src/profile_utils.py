"""Peak CUDA memory, token throughput, and stage latency profiling utilities."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import time
from typing import Iterator

import torch


@dataclass
class StageMetrics:
    stage: str
    elapsed_s: float
    peak_mem_mb: float
    tokens: int = 0
    tokens_per_s: float = 0.0


class StageProfiler:
    """Lightweight stage profiler recording latency, tokens/s, and CUDA peak memory."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.records: list[StageMetrics] = []

    def reset(self) -> None:
        self.records.clear()

    @contextmanager
    def track(self, stage: str, tokens: int = 0) -> Iterator[list[int]]:
        """Context manager yielding a 1-element mutable token counter `[tokens]`.

        Callers may update `token_box[0]` inside the block when exact generated
        token counts are only known after execution.
        """
        token_box = [tokens]
        if not self.enabled:
            yield token_box
            return

        has_cuda = torch.cuda.is_available()
        if has_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        yield token_box
        if has_cuda:
            torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0

        peak_mem_mb = (
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if has_cuda else 0.0
        )
        final_tokens = token_box[0]
        tokens_per_s = final_tokens / elapsed_s if elapsed_s > 0 and final_tokens > 0 else 0.0
        self.records.append(
            StageMetrics(
                stage=stage,
                elapsed_s=elapsed_s,
                peak_mem_mb=peak_mem_mb,
                tokens=final_tokens,
                tokens_per_s=tokens_per_s,
            )
        )

    def last(self) -> StageMetrics:
        assert self.records, "No profiling records have been captured yet."
        return self.records[-1]

    def to_dicts(self) -> list[dict[str, float | int | str]]:
        return [asdict(r) for r in self.records]

    def format_markdown_table(self) -> str:
        lines = [
            "| Stage | Latency (s) | Peak VRAM (MB) | Tokens | Throughput (tok/s) |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
        for r in self.records:
            lines.append(
                f"| {r.stage} | {r.elapsed_s:.4f} | {r.peak_mem_mb:.1f} | "
                f"{r.tokens} | {r.tokens_per_s:.1f} |"
            )
        return "\n".join(lines)
