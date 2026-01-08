import random
import numpy as np
import torch

def set_seed(seed: int, deterministic: bool = False) -> None:
    """
    设置: random、numpy、torch、torch.cuda 的随机种子。
    可选: torch.backends.cudnn.deterministic、torch.backends.cudnn.benchmark
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def get_rng_state() -> dict:
    """
     获取当前的 RNG state。
    返回一个 dict, 包含 python/numpy/torch/cuda 的 RNG state。
    """
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }
    return state


def set_rng_state(state: dict) -> None:
    """
    设置 RNG state。
    state: 由 get_rng_state() 返回的 dict。
    """
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])