# train.py
import argparse
import time
import math
import os
import sys
import platform
import subprocess
from datetime import datetime
from src.utils.seed import set_seed
from src.utils.meta import collect_meta, write_meta
from src.utils.logger import Logger, get_gpu_memory_stats
from src.models.baseline_lm import Bigram, SingleLayerGRULM
from src.data.build_data import build_dataloaders
from src.utils.checkpoint import cleanup_checkpoints, load_checkpoint, latest_checkpoint, save_checkpoint
from src.utils.seed import set_rng_state, get_rng_state

import torch
import torch.nn.functional as F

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
    text_path = cfg.data.text_path
    cache_dir = cfg.get("data.cache_dir", "data/cache")

    block_size = int(cfg.data.block_size)
    batch_size = int(cfg.train.batch_size)
    num_workers = int(cfg.get("data.num_workers", 2))
    val_ratio = float(cfg.get("data.val_ratio", 0.01))

    train_loader, val_loader, char_tokenizer = build_dataloaders(
        text_path=text_path,
        cache_dir=cache_dir,
        block_size=block_size,
        batch_size=batch_size,
        num_workers=num_workers,
        val_ratio=val_ratio,
    )

    # 更新 vocab_size 回 cfg（后面建模型会用到）
    cfg.set("data.vocab_size", char_tokenizer.vocab_size, create=True)

    return train_loader, val_loader, char_tokenizer
    

def build_model(cfg):
    """
    返回一个 torch.nn.Module。
    """
    vocab_size=cfg.data.vocab_size
    embedding_dim=cfg.model.d_model

    return SingleLayerGRULM(vocab_size, embedding_dim)

class Trainer:
    """
    最小 Trainer 壳：你后面把 train loop 放这里。
    """
    def __init__(self, cfg, model, train_loader, run_dir: str, logger: Logger, val_loader=None):
        self.cfg = cfg
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.run_dir = run_dir
        self.logger = logger
        self.ckpt_dir = os.path.join(run_dir, "ckpt")
        self.resume_path = cfg.get("train.resume", "")

    def train(self):

        cfg = self.cfg
        model = self.model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.train.lr))

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        log_every = int(cfg.get("train.log_every", 10))
        eval_every = int(cfg.get("train.eval_every", 50))
        max_steps = int(cfg.train.max_steps)
        grad_clip = float(cfg.get("train.grad_clip", 1.0))
        save_every = int(cfg.get("train.save_every", 200))
        keep_last_n = int(cfg.get("train.keep_last_n", 3))

        # 可选：从 checkpoint 恢复
        ckpt_path = None
        if self.resume_path:
            ckpt_path = self.resume_path
        else:
            ckpt_path = latest_checkpoint(self.ckpt_dir)

        global_step = 0
        tokens_seen = 0

        if ckpt_path is not None:
            print(f"[ckpt] Resuming from {ckpt_path}")
            ckpt = load_checkpoint(
                ckpt_path,
                model=model,
                optimizer=optimizer,
                map_location=device,
            )
            global_step = ckpt.get("global_step", 0)
            tokens_seen = ckpt.get("tokens_seen", 0)
            if "rng_state" in ckpt:
                try:
                    set_rng_state(ckpt["rng_state"])
                except Exception as e:
                    print(f"[ckpt] Warning: failed to restore RNG state: {e}")
        else:
            print("[ckpt] No checkpoint found, training from scratch.")


        for batch in self.train_loader:
            if global_step >= max_steps:
                break

            t0 = time.perf_counter()

            x, y = batch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            B, T = x.shape

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)  # (B,T,V)
            if logits.dim() != 3:
                raise ValueError(f"Expected logits shape (B,T,V), got {tuple(logits.shape)}")

            _, _, V = logits.shape
            loss = F.cross_entropy(logits.reshape(B * T, V), y.reshape(B * T))

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()

            step_time = time.perf_counter() - t0
            tokens_per_sec = (B * T) / max(step_time, 1e-12)

            lr = optimizer.param_groups[0]["lr"]

            loss_val = float(loss.detach().cpu())
            ppl = math.exp(min(loss_val, 20.0))

            if global_step % log_every == 0:
                gn = float(grad_norm) if grad_norm is not None else float("nan")
                scalars = {
                    "train/loss": loss_val,
                    "train/ppl": ppl,
                    "train/lr": lr,
                    "train/grad_norm": gn,
                    "perf/step_time": step_time,
                    "perf/tokens_per_sec": tokens_per_sec,
                }
                scalars.update(get_gpu_memory_stats())

                self.logger.log_scalars(global_step, scalars)
                self.logger.flush()

                print(
                    f"step={global_step:06d} loss={loss_val:.4f} ppl={ppl:.2f} "
                    f"lr={lr:.2e} grad_norm={gn:.2f} tok/s={tokens_per_sec:.0f} "
                    f"step_time={step_time*1000:.1f}ms"
                )

            if self.val_loader is not None and (global_step % eval_every == 0):
                self.evaluate(global_step)
            
            # 保存 checkpoint
            tokens_seen += int(B * T)
            if save_every > 0 and (global_step % save_every == 0):
                ckpt_path = os.path.join(self.ckpt_dir, f"ckpt_step_{global_step:06d}.pt")
                save_checkpoint(
                    ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=None,
                    scaler=None,
                    cfg=cfg,  # 保存最终 cfg 的 dict 版本
                    global_step=global_step,
                    tokens_seen=tokens_seen,
                    rng_state=get_rng_state(),
                )
                cleanup_checkpoints(self.ckpt_dir, keep_last_n=keep_last_n)
                print(f"[ckpt] Saved: {ckpt_path}")
            
            global_step += 1
        
        final_path = os.path.join(self.ckpt_dir, f"ckpt_step_{global_step:06d}.pt")
        save_checkpoint(
            final_path,
            model=model,
            optimizer=optimizer,
            cfg=cfg,
            global_step=global_step,
            tokens_seen=tokens_seen,
            rng_state=get_rng_state(),
        )
        cleanup_checkpoints(self.ckpt_dir, keep_last_n=keep_last_n)
        print(f"[ckpt] Saved final: {final_path}")


    def evaluate(self, global_step: int):
        if not self.val_loader:
            return

        cfg = self.cfg
        model = self.model
        device = next(model.parameters()).device

        model.eval()

        total_loss = 0.0
        total_tokens = 0

        with torch.no_grad():
            for batch in self.val_loader:
                x, y = batch
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                B, T = x.shape

                logits = model(x)  # (B,T,V)
                if logits.dim() != 3:
                    raise ValueError(f"Expected logits shape (B,T,V), got {tuple(logits.shape)}")

                _, _, V = logits.shape
                loss = F.cross_entropy(logits.reshape(B * T, V), y.reshape(B * T), reduction="sum")

                total_loss += float(loss.detach().cpu())
                total_tokens += B * T
        
        avg_loss = total_loss / total_tokens
        ppl = math.exp(min(avg_loss, 20.0))

        self.logger.log_scalars(
            global_step,
            {
                "val/loss": avg_loss,
                "val/ppl": ppl,
            },
        )

        self.logger.flush()
        model.train()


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

    # 1) load base config
    cfg = load_config(args.config)

    # 2) apply overrides -> new cfg
    overrides = parse_overrides(args.override) if args.override else {}
    if overrides:
        cfg = apply_overrides(cfg, overrides, allow_create=True)

    train_loader, val_loader, char_tokenizer = build_dataloader(cfg)

    # 3) validate
    validate_config(cfg)

    # 4) resolve run_dir
    run_dir = args.run_dir or resolve_run_dir(cfg, root="runs")
    os.makedirs(run_dir, exist_ok=True)

    # 5) save final config (after overrides)
    save_config(cfg, os.path.join(run_dir, "config.yaml"))

    # -------------------------
    # A1) setup logger (VERY EARLY)
    # -------------------------
    tb_dir = os.path.join(run_dir, "tb")
    logger = Logger(log_dir=tb_dir, cfg=cfg, enabled=True)
    print(f"TensorBoard logdir: {tb_dir}")

    # -------------------------
    # A2) set seed (VERY EARLY)
    # -------------------------
    seed = cfg.get("train.seed", 1337)
    deterministic = cfg.get("train.deterministic", False)
    set_seed(int(seed), deterministic=bool(deterministic))

    # -------------------------
    # A3) write meta.json
    # -------------------------
    meta = collect_meta(sys.argv)
    # 把关键训练配置也写进去（推荐）
    meta["train_seed"] = int(seed)
    meta["train_deterministic"] = bool(deterministic)
    meta_path = write_meta(run_dir, meta)

    print("===== Run Info =====")
    print(f"run_dir: {run_dir}")
    print(f"meta: {meta_path}")
    print("====================")

    # 6) print config (human-readable)
    print("===== Final Config =====")
    print(cfg.pretty())
    print("========================")

    # 7) freeze config before training
    cfg.freeze()

    # 8) build trainer
    model = build_model(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    trainer = Trainer(cfg=cfg, model=model, train_loader=train_loader, val_loader=val_loader, run_dir=run_dir, logger=logger)
    trainer.train()



    logger.flush()
    logger.close()

if __name__ == "__main__":
    main()
