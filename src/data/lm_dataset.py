from __future__ import annotations
import torch
from typing import List, Tuple
from torch.utils.data import Dataset

class LMDataset(Dataset):
    """
    语言模型数据集。
    假设数据已经被处理成 token id 列表，并存储在 self.data 中。
    每个样本是一个长度为 block_size 的序列，目标是一个长度为 block_size 的 next token 序列。
    """
    def __init__(self, data: List[int], block_size: int) -> None:
        self.data = torch.tensor(data, dtype=torch.long)
        self.block_size = block_size

        assert block_size > 0, "block_size must be positive"
        assert len(data) >= block_size + 1, "data length must be at least block_size + 1"

    def __len__(self) -> int:
        return len(self.data) - self.block_size
    
    def __getitem__(self, idx: int) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        返回一个样本：
        - x: 输入序列，长度为 block_size
        - y: 目标序列，长度为 block_size
        """
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + 1 + self.block_size]
        return x, y