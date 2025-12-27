import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
class ScaledDotProductAttention(nn.Module):
    """
    Computes:
        Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V
    """

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,   # (batch, heads, seq_len, d_k)
        key: torch.Tensor,     # (batch, heads, seq_len, d_k)
        value: torch.Tensor,   # (batch, heads, seq_len, d_v)
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        d_k = query.size(-1)

        # (Q · Kᵀ)
        scores = torch.matmul(query, key.transpose(-2, -1))

        # scale
        scores = scores / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 1, float("-inf"))

        # softmax over keys
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # weighted sum of values
        output = torch.matmul(attn_weights, value)

        return output, attn_weights

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention mechanism.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0
    ):
        super().__init__()

        assert d_model % n_heads == 0, \
            "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # linear projections
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.attention = ScaledDotProductAttention(dropout)

    def forward(
        self,
        query: torch.Tensor,  # (batch, seq_len, d_model)
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        batch_size, seq_len, _ = query.size()

        # project and split into heads
        q = self.w_q(query).view(
            batch_size, seq_len, self.n_heads, self.d_k
        ).transpose(1, 2)

        k = self.w_k(key).view(
            batch_size, seq_len, self.n_heads, self.d_k
        ).transpose(1, 2)

        v = self.w_v(value).view(
            batch_size, seq_len, self.n_heads, self.d_k
        ).transpose(1, 2)

        # apply attention
        attn_output, attn_weights = self.attention(q, k, v, mask)

        # concatenate heads
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(
            batch_size, seq_len, self.d_model
        )

        # final linear projection
        output = self.w_o(attn_output)

        return output, attn_weights
