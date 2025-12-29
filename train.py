# train.py
import argparse
import os
import sys
import platform
import subprocess
from datetime import datetime

import torch

# 按你的文件位置调整 import 路径
from configs.config import (
    load_config,
    save_config,
    parse_overrides,
    apply_overrides,          # 返回新 cfg 的版本
    validate_config,
    resolve_run_dir,
)

# -----------------------------
# 可选：环境信息打印（科研很有用）
# -----------------------------
def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"

def print_env():
    print("===== Environment =====")
    print(f"time: {datetime.now().isoformat(timespec='seconds')}")
    print(f"python: {sys.version.split()[0]}")
    print(f"platform: {platform.platform()}")
    print(f"pytorch: {torch.__version__}")
    print(f"cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda version: {torch.version.cuda}")
        n = torch.cuda.device_count()
        print(f"num gpus: {n}")
        for i in range(n):
            print(f"  gpu[{i}]: {torch.cuda.get_device_name(i)}")
    print(f"git commit: {get_git_commit()}")
    print("=======================")

# -----------------------------
# TODO: 这些函数你后面按模块实现
# -----------------------------
def build_dataloader(cfg):
    """
    返回一个可迭代对象 train_loader（以及可选 val_loader）。
    这里先留空壳，确保入口可跑通。
    """
    raise NotImplementedError("Implement build_dataloader(cfg)")

def build_model(cfg):
    """
    返回一个 torch.nn.Module。
    """
    raise NotImplementedError("Implement build_model(cfg)")

class Trainer:
    """
    最小 Trainer 壳：你后面把 train loop 放这里。
    """
    def __init__(self, cfg, model, train_loader, run_dir: str):
        self.cfg = cfg
        self.model = model
        self.train_loader = train_loader
        self.run_dir = run_dir

    def train(self):
        raise NotImplementedError("Implement Trainer.train()")

# -----------------------------
# 主入口
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    p.add_argument(
        "--override",
        type=str,
        nargs="*",
        default=[],
        help="Override config items. Example: train.lr=3e-4 model.n_layers=6",
    )
    p.add_argument(
        "--run_dir",
        type=str,
        default=None,
        help="Optional: manually set run directory. If not set, auto-generate.",
    )
    return p.parse_args()

def main():
    args = parse_args()
    print_env()

    # 1) load base config
    cfg = load_config(args.config)

    # 2) apply overrides -> new cfg
    overrides = parse_overrides(args.override) if args.override else {}
    if overrides:
        cfg = apply_overrides(cfg, overrides, allow_create=True)

    # 3) validate (再验证一次也无妨：确保 base config 也正确)
    validate_config(cfg)

    # 4) resolve run_dir
    run_dir = args.run_dir or resolve_run_dir(cfg, root="runs")
    os.makedirs(run_dir, exist_ok=True)

    # 5) save final config (after overrides)
    save_config(cfg, os.path.join(run_dir, "config.yaml"))

    # 6) print config (human-readable)
    print("===== Final Config =====")
    print(cfg.pretty())
    print(f"run_dir: {run_dir}")
    print("========================")

    # 7) freeze config before training
    cfg.freeze()

    # 8) build data/model/trainer
    train_loader = build_dataloader(cfg)
    model = build_model(cfg)

    trainer = Trainer(cfg=cfg, model=model, train_loader=train_loader, run_dir=run_dir)
    trainer.train()

if __name__ == "__main__":
    main()
