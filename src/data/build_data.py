from __future__ import annotations
import os

import torch
from src.data.char_tokenizer import CharTokenizer
from src.data.lm_dataset import LMDataset
from typing import Tuple, List
from torch.utils.data import DataLoader, RandomSampler

def read_text(path: str) -> str:
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()
    
def build_tokenizer_and_ids(text_path: str, cache_dir: str) -> Tuple[CharTokenizer, List[int]]:
    """
    构建字符级别的 tokenizer，并返回文本对应的 token id 列表。
    如果 cache_dir 下已有 tokenizer 文件，则直接加载。
    否则从文本构建 tokenizer 并保存到 cache_dir。
    """
    os.makedirs(cache_dir, exist_ok=True)
    tokenizer_path = os.path.join(cache_dir, "char_tokenizer.json")
    text = read_text(text_path)

    if os.path.exists(tokenizer_path):
        tokenizer = CharTokenizer.load(tokenizer_path)
    else:
        tokenizer = CharTokenizer.from_text(text)
        tokenizer.save(tokenizer_path)

    token_ids = tokenizer.encode(text)

    return tokenizer, token_ids

def build_dataloaders(
    text_path: str,
    cache_dir: str,
    block_size: int,
    batch_size: int,
    num_workers: int = 2,
    val_ratio: float = 0.01,
) -> Tuple[DataLoader, DataLoader, CharTokenizer]:
    """
    构建训练与验证用的 DataLoader。
    - `input`:
        - `text_path`: 文本文件路径
        - `cache_dir`: 用于缓存 tokenizer 的目录
        - `block_size`: 每个样本的序列长度
        - `batch_size`: batch 大小
        - `num_workers`: DataLoader 的 num_workers
        - `val_ratio`: 验证集比例
    - `output`:
        - `train_loader`: 训练集 DataLoader
        - `val_loader`: 验证集 DataLoader
        - `tokenizer`: CharTokenizer 实例
    """
    tokenizer, token_ids = build_tokenizer_and_ids(text_path, cache_dir)

    n = len(token_ids)
    n_val = max(int(n * val_ratio), block_size + 1)

    train_ids = token_ids[: n - n_val]
    val_ids = token_ids[n - n_val :]

    train_dataset = LMDataset(train_ids, block_size)
    val_dataset = LMDataset(val_ids, block_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=RandomSampler(train_dataset),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    return train_loader, val_loader, tokenizer