# utils/checkpoint.py
from __future__ import annotations
import os
import glob
import time
from typing import Any, Optional, Dict

import torch


def _atomic_save(obj: Dict[str, Any], path: str) -> None:
    """先写临时文件再 rename，避免中断导致 ckpt 损坏。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)  # atomic on POSIX


def save_checkpoint(
    path: str,
    *,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    cfg: Optional[Any] = None,
    global_step: int = 0,
    tokens_seen: int = 0,
    rng_state: Optional[dict] = None,
    extra: Optional[dict] = None,
) -> None:
    ckpt: Dict[str, Any] = {
        "global_step": int(global_step),
        "tokens_seen": int(tokens_seen),
        "time": time.time(),
        "model": model.state_dict(),
    }
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        ckpt["scaler"] = scaler.state_dict()
    if rng_state is not None:
        ckpt["rng_state"] = rng_state
    if cfg is not None:
        # 尽量保存纯 dict，避免 pickle 风险
        try:
            ckpt["cfg"] = cfg.to_dict()
        except Exception:
            ckpt["cfg"] = str(cfg)
    if extra:
        ckpt["extra"] = extra

    _atomic_save(ckpt, path)


def load_checkpoint(
    path: str,
    *,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=map_location)

    model.load_state_dict(ckpt["model"], strict=strict)

    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])

    return ckpt


def latest_checkpoint(ckpt_dir: str) -> Optional[str]:
    """返回 ckpt_dir 下最新的 checkpoint 路径（按 global_step 命名排序更稳）。"""
    pattern = os.path.join(ckpt_dir, "ckpt_step_*.pt")
    paths = glob.glob(pattern)
    if not paths:
        return None

    def step_from_name(p: str) -> int:
        base = os.path.basename(p)
        # ckpt_step_000123.pt
        s = base.replace("ckpt_step_", "").replace(".pt", "")
        try:
            return int(s)
        except ValueError:
            return -1

    paths.sort(key=step_from_name)
    return paths[-1]


def cleanup_checkpoints(ckpt_dir: str, keep_last_n: int) -> None:
    """只保留最近 keep_last_n 个 ckpt_step_*.pt。"""
    if keep_last_n <= 0:
        return
    pattern = os.path.join(ckpt_dir, "ckpt_step_*.pt")
    paths = glob.glob(pattern)
    if len(paths) <= keep_last_n:
        return

    def step_from_name(p: str) -> int:
        base = os.path.basename(p)
        s = base.replace("ckpt_step_", "").replace(".pt", "")
        try:
            return int(s)
        except ValueError:
            return -1

    paths.sort(key=step_from_name)
    to_delete = paths[:-keep_last_n]
    for p in to_delete:
        try:
            os.remove(p)
        except FileNotFoundError:
            pass
