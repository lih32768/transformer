from __future__ import annotations
from typing import Dict, List
from dataclasses import dataclass
import json

@dataclass
class CharTokenizer:
    """
    一个简单的字符级别 tokenizer。
    """
    stoi: Dict[str, int]
    itos: Dict[int, str]

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        vocab = sorted(list(set(text)))
        stoi = {ch : i for i, ch in enumerate(vocab)}
        itos = {i : ch for i, ch in enumerate(vocab)}
        return cls(stoi=stoi, itos=itos)
    
    def encode(self, text: str) -> List[int]:
        return [self.stoi[ch] for ch in text]
    
    def decode(self, tokens: List[int]) -> str:
        return ''.join([self.itos[tok] for tok in tokens])
    
    def save(self, path: str) -> None:
        obj = {'stoi': self.stoi}
        with open(path, 'w') as f:
            json.dump(obj, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> CharTokenizer:
        with open(path, 'r') as f:
            obj = json.load(f)
        stoi = obj['stoi']
        itos = {int(i): ch for ch, i in stoi.items()}
        return cls(stoi=stoi, itos=itos)