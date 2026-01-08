
from typing import Any
import yaml
import os
from datetime import datetime
import hashlib
import json

MISSING = object()

class Config:
    def __init__(self, data: dict, *, frozen: bool = False) -> None:
        object.__setattr__(self, '_frozen', frozen)

        for key, value in data.items():
            if key.startswith("_"):
                raise ValueError(f"Config key '{key}' is reserved (starts with '_').")
            if isinstance(value, dict):
                value = Config(value, frozen=frozen)
            object.__setattr__(self, key, value)
    
    def __setattr__(self, key: str, value) -> None:
        if key.startswith('_'):
            object.__setattr__(self, key, value)
            return

        if self._frozen:
            raise AttributeError(
                f"Config is frozen. Cannot set attribute '{key}'."
            )

        if isinstance(value, dict):
            value = Config(value, frozen=self._frozen)

        object.__setattr__(self, key, value)
    
    def freeze(self) -> None:
        object.__setattr__(self, '_frozen', True)
        for  value in self.__dict__.values():
            if isinstance(value, Config):
                value.freeze()
    
    def is_frozen(self) -> bool:
        return self._frozen
    
    
    def get(self, path: str, default: Any = MISSING) -> Any:
        keys = path.split('.')
        current = self
        for key in keys:
            if not hasattr(current, key):
                if default is MISSING:
                    raise KeyError(f"Key '{key}' not found in path '{path}'.")
                return default
            current = getattr(current, key)
        return current
    
    def set(self, path: str, value: Any, *, create: bool = False) -> None:
        if self._frozen:
            raise AttributeError("Config is frozen. Cannot set attribute.")

        keys = path.split('.')
        current = self
        for key in keys[:-1]:
            if not hasattr(current, key):
                if create:
                    setattr(current, key, {})
                else:
                    raise KeyError(f"Key '{key}' not found in path '{path}'.")
            current = getattr(current, key)
        
        setattr(current, keys[-1], value)

    def to_dict(self) -> dict:
        result = {}
        for key, value in self.__dict__.items():
            if key.startswith('_'):
                continue
            if isinstance(value, Config):
                value = value.to_dict()
            result[key] = value
        return result
    
    def copy(self, deep: bool = True) -> "Config":
        """
        复制配置。deep=True 返回完全独立副本；
        deep=False 也只复制“用户字段”，不携带内部 _frozen 等状态字段到 data 里。
        """
        if deep:
            data = self.to_dict()  # 下面我也会建议你把 to_dist 改名为 to_dict
            return Config(data, frozen=self._frozen)

        # shallow: 只复制当前层用户字段；子 Config 引用保持共享（浅拷贝语义）
        data = {}
        for k, v in self.__dict__.items():
            if k.startswith("_"):
                continue
            data[k] = v  # 注意：Config 子对象不展开，保持引用
        new_cfg = Config({}, frozen=self._frozen)
        # 直接塞进去（不走 __setattr__ 也行，但走也可以，只要未冻结）
        for k, v in data.items():
            object.__setattr__(new_cfg, k, v)
        return new_cfg

    
    def pretty(self) -> str:
        """
        面向人类阅读的 pretty 输出：包含 frozen 信息。
        """
        body = yaml.dump(self.to_dict(), sort_keys=False, allow_unicode=True)
        return f"# frozen: {self._frozen}\n{body}"

    def __repr__(self) -> str:
        return f"Config(frozen={self._frozen}, data={self.to_dict()})"

def _normalize_types(obj):
    if isinstance(obj, dict):
        return {k: _normalize_types(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_types(v) for v in obj]
    if isinstance(obj, str):
        return infer_type(obj)
    return obj


def load_config(path: str) -> Config:
    with open(path, 'r') as f:
        data = yaml.safe_load(f) or {}

    data = _normalize_types(data)
    return Config(data)


def save_config(cfg: Config, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, 'w') as f:
        yaml.dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)

def parse_overrides(items: list[str]) -> dict[str, str]:
    """
    功能：解析命令行覆盖参数。把 ["train.lr=3e-4", "model.n_layers=6"] 解析为键值对。
    - `input`: `items: list[str]`，通常来自 `argparse` 的 `--override` 或剩余参数
    - `output`: `dict[path, raw_value_str]`
    """
    overrides = {}
    for item in items:
        if '=' not in item:
            raise ValueError(f"Invalid override format: '{item}'. Expected 'path=value'.")
        path, value = item.split('=', 1)
        overrides[path] = value
    return overrides

def infer_type(raw: str) -> Any:
    """
    把命令行字符串转换为 Python 类型。
    支持: None/bool/int/float/list/dict/str
    规则：只有明显像容器（[...] 或 {...}）才尝试解析，避免误解析普通字符串。
    """
    s = raw.strip()
    sl = s.lower()

    # None
    if sl in ("none", "null"):
        return None

    # Bool
    if sl in ("true", "false"):
        return sl == "true"

    # Int（先 int，再 float，避免把 "1" 变成 1.0）
    if s.isdigit() or (s.startswith(("+", "-")) and s[1:].isdigit()):
        try:
            return int(s)
        except Exception:
            pass

    # Float（覆盖 0.1, 1e-3, -2.5 等）
    if any(ch in s for ch in (".", "e", "E")):
        try:
            return float(s)
        except ValueError:
            pass

    # list / dict：只在明显像容器时解析
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
        # 先 JSON（更严格），失败再 YAML（更宽松）
        try:
            return json.loads(s)
        except Exception:
            try:
                return yaml.safe_load(s)
            except Exception:
                return raw

    # 默认：字符串
    return raw

def apply_overrides_inplace(cfg: Config, overrides: dict[str, str], *, allow_create: bool = False) -> Config:
    """
    功能：把覆盖应用到 cfg
    - `input`:
        - `cfg`: `Config`
        - `overrides`: `dict[path -> raw string]`
        - `allow_create`: 是否允许新建不存在的字段
    - `output`: `Config`，应用覆盖后的配置
    """
    for path, raw_value in overrides.items():
        value = infer_type(raw_value)
        cfg.set(path, value, create=allow_create)
    
    validate_config(cfg)
    return cfg

def apply_overrides(cfg: Config, overrides: dict[str, str], *, allow_create: bool = False) -> Config:
    """
    功能：复制 cfg 并把覆盖应用到副本上，返回新 cfg。
    - `input`:
        - `cfg`: `Config`
        - `overrides`: `dict[path -> raw string]`
        - `allow_create`: 是否允许新建不存在的字段
    - `output`: `Config`，应用覆盖后的新配置
    """
    new_cfg = cfg.copy(deep=True)
    return apply_overrides_inplace(new_cfg, overrides, allow_create=allow_create)

def validate_config(cfg: Config) -> None:
    # 更友好的缺字段提示
    try:
        d_model = cfg.model.d_model
        n_heads = cfg.model.n_heads
        block_size = cfg.data.block_size
        lr = cfg.train.lr
        batch_size = cfg.train.batch_size
    except AttributeError as e:
        raise KeyError(f"Missing required config field: {e}") from e

    if d_model % n_heads != 0:
        raise ValueError(f"model.d_model ({d_model}) must be divisible by model.n_heads ({n_heads}).")
    if block_size <= 0:
        raise ValueError("data.block_size must be greater than 0.")
    if lr <= 0:
        raise ValueError("train.lr must be greater than 0.")
    if batch_size <= 0:
        raise ValueError("train.batch_size must be greater than 0.")

def resolve_run_dir(cfg: Config, root: str = "runs") -> str:
    """
    功能：为本次实验创建唯一目录（时间戳+短 hash），用于存日志与 ckpt。
    - `input`:
        - `cfg`: `Config`
        - `root`: 根目录
    - `output`: 
        - `run_dir`: `str`，唯一目录路径
    """

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_hash = config_hash(cfg, ignore_keys=['run_name', 'output_dir'])
    run_dir = os.path.join(root, f"{timestamp}_{short_hash}")

    os.makedirs(run_dir, exist_ok=True)
    return run_dir

def config_hash(cfg: Config, *, ignore_keys: list[str] | None = None) -> str:
    """
    功能：根据配置生成稳定 hash（对比实验/去重很有用）。
    - `input`:
        - `cfg`: `Config`
        - `ignore_keys`: `list[str] | None`，忽略字段(如 `run_name`, `output_dir`)
    - `output`:
        - `str`: 短 `hash`
    """
    cfg_dict = cfg.to_dict()

    if ignore_keys:
        for key in ignore_keys:
            parts = key.split('.')
            current = cfg_dict
            for part in parts[:-1]:
                if part in current and isinstance(current[part], dict):
                    current = current[part]
                else:
                    current = None
                    break
            if current and parts[-1] in current:
                del current[parts[-1]]

    cfg_str = json.dumps(cfg_dict, sort_keys=True).encode('utf-8')
    short_hash = hashlib.sha1(cfg_str).hexdigest()[:8]
    return short_hash

if __name__ == "__main__":

    cfg = load_config("configs/debug.yaml")

    # 点号访问
    print(cfg.train.lr)           # 0.0003
    print(cfg.model.n_layers)     # 6

    # 训练前可修改
    cfg.train.lr = 1e-3
    print(cfg.train.lr)           # 0.001

    # 冻结
    # cfg.freeze()

    # 训练后禁止修改
    # cfg.train.lr = 5e-4           # ❌ AttributeError

    tests = [
        "train.lr=3e-4",
        "train.fp16=false",
        "train.seed=-1",
        "data.special_tokens=['<pad>','<eos>']",
        "model.kwargs={dropout: 0.1, bias: false}",
        "misc.json={\"a\": 1, \"b\": [1,2]}",
        "misc.none=null",
    ]
    overrides = parse_overrides(tests)
    for k, v in overrides.items():
        print(k, infer_type(v), type(infer_type(v)))
    
    print("Before overrides:")
    print(cfg)
    cfg_new = apply_overrides(cfg, overrides, allow_create=True)
    print("After overrides:")
    print(cfg_new)

