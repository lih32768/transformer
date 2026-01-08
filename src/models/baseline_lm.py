import torch
import torch.nn as nn

class Bigram(nn.Module):
    """
    一个非常基础的语言模型，仅供测试和调试使用。
    """
    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lm_head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        输入：
            input_ids: (batch_size, seq_len) 的 token id 张量
        输出：
            logits: (batch_size, seq_len, vocab_size) 的预测分布张量
        """
        x = self.embedding(input_ids)  # (B, L, H)
        logits = self.lm_head(x)       # (B, L, V)
        return logits
    
class SingleLayerGRULM(nn.Module):
    """
    使用单层 GRU 的语言模型。
    """
    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.gru = nn.GRU(embedding_dim, embedding_dim, batch_first=True)
        self.lm_head = nn.Linear(embedding_dim, vocab_size)
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        输入：
            input_ids: (batch_size, seq_len) 的 token id 张量
        输出：
            logits: (batch_size, seq_len, vocab_size) 的预测分布张量
        """
        x = self.embedding(input_ids)      # (B, L, H_emb)
        gru_out, _ = self.gru(x)           # (B, L, H_hidden)
        logits = self.lm_head(gru_out)     # (B, L, V)
        return logits