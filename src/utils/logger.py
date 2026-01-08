# utils/logger.py
from __future__ import annotations

import os
from typing import Dict, Any, Optional

import torch
from torch.utils.tensorboard import SummaryWriter


class Logger:
    """
    一个很薄的 TensorBoard logger 封装：
    - log_scalars(step, dict)
    - flush/close
    """
    def __init__(self, log_dir: str, cfg: Any, *, enabled: bool = True) -> None:
        self.log_dir = log_dir
        self.enabled = enabled
        self.writer: Optional[SummaryWriter] = None

        if self.enabled:
            os.makedirs(log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=log_dir)

            # 保存一份 config（便于在 TB 里回看）
            try:
                text = cfg.pretty() if hasattr(cfg, "pretty") else str(cfg)
                self.writer.add_text("config", f"<pre>{text}</pre>", global_step=0)
            except Exception:
                pass

    def log_scalars(self, step: int, scalars: Dict[str, float]) -> None:
        if not self.enabled or self.writer is None:
            return

        for k, v in scalars.items():
            if v is None:
                continue
            # 确保是 python float，避免 tensor 直接写入导致问题
            try:
                v = float(v)
            except Exception:
                continue
            self.writer.add_scalar(k, v, step)

    def flush(self) -> None:
        if self.writer is not None:
            self.writer.flush()

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.writer = None


def get_gpu_memory_stats() -> Dict[str, float]:
    """
    返回常用显存指标（单位 MB），没有 CUDA 时返回空 dict。
    """
    if not torch.cuda.is_available():
        return {}
    return {
        "gpu/mem_allocated_mb": torch.cuda.memory_allocated() / (1024**2),
        "gpu/mem_reserved_mb": torch.cuda.memory_reserved() / (1024**2),
        "gpu/max_mem_allocated_mb": torch.cuda.max_memory_allocated() / (1024**2),
    }
