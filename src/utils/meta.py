# utils/meta.py
from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime
from typing import Any, Dict, Optional

import torch


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def _get_git_status_dirty() -> Optional[bool]:
    try:
        out = subprocess.check_output(["git", "status", "--porcelain"]).decode().strip()
        return len(out) > 0
    except Exception:
        return None


def collect_meta(command_argv: list[str]) -> Dict[str, Any]:
    """
    收集实验元信息（尽量不抛异常；拿不到就给 unknown/None）。
    """
    meta: Dict[str, Any] = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(command_argv),
        "git_commit": _get_git_commit(),
        "git_dirty": _get_git_status_dirty(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "pytorch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
    }

    if torch.cuda.is_available():
        meta["num_gpus"] = torch.cuda.device_count()
        meta["gpus"] = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            meta["gpus"].append(
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "total_memory_gb": round(props.total_memory / (1024**3), 2),
                    "capability": f"{props.major}.{props.minor}",
                }
            )
    else:
        meta["num_gpus"] = 0
        meta["gpus"] = []

    return meta


def write_meta(run_dir: str, meta: Dict[str, Any], filename: str = "meta.json") -> str:
    """
    把 meta 写到 run_dir/meta.json，返回写入路径。
    """
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, sort_keys=True)
    return path
