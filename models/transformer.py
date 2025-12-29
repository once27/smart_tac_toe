"""
Transformer model for Tic Tac Toe.

This model outputs:
- Policy: probability distribution over 9 moves
- Value: evaluation of the board in [-1, 1]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict

from models.attention import MultiHeadAttention
from models.positional_encoding import (
    LearnedPositionalEncoding,
    SpatialPositionalEncoding
)

class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class TransformerBlock(nn.Module):
    """
    Single Transformer block with Pre-LayerNorm.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        super().__init__()

        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ):
        # Self-attention (Pre-LN)
        normed = self.norm1(x)
        attn_out, attn_weights = self.attention(
            normed, normed, normed, mask
        )
        x = x + self.dropout(attn_out)

        # Feed-forward (Pre-LN)
        normed = self.norm2(x)
        x = x + self.dropout(self.feed_forward(normed))

        return x, attn_weights

class TicTacToeTransformer(nn.Module):
    """
    Complete Transformer for Tic Tac Toe.
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
        dropout: float = 0.1,
        positional_encoding: str = "learned"
    ):
        super().__init__()

        self.d_model = d_model

        # Token embedding: 0=empty, 1=X, 2=O
        self.token_embed = nn.Embedding(3, d_model)

        # Positional encoding
        if positional_encoding == "spatial":
            self.pos_encode = SpatialPositionalEncoding(d_model, dropout)
        else:
            self.pos_encode = LearnedPositionalEncoding(d_model, dropout=dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

        # Policy head (per-position)
        self.policy_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1)
        )

        # Value head (global)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Tanh()
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        board_state: torch.Tensor,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            board_state: (batch, 9) with values {0,1,2}
        """

        # Embed tokens
        x = self.token_embed(board_state)        # (batch, 9, d_model)
        x = self.pos_encode(x)

        attention_maps = []

        # Transformer layers
        for block in self.blocks:
            x, attn = block(x)
            if return_attention:
                attention_maps.append(attn)

        x = self.final_norm(x)

        # Policy head
        policy_logits = self.policy_head(x).squeeze(-1)  # (batch, 9)

        # Mask illegal moves
        illegal_mask = board_state != 0
        policy_logits = policy_logits.masked_fill(
            illegal_mask, float("-inf")
        )

        # Value head (global)
        pooled = x.mean(dim=1)  # (batch, d_model)
        value = self.value_head(pooled)  # (batch, 1)

        out = {
            "policy_logits": policy_logits,
            "policy": F.log_softmax(policy_logits, dim=-1),
            "value": value
        }

        if return_attention:
            out["attention"] = attention_maps

        return out

    @torch.no_grad()
    def get_move(
        self,
        board_state: torch.Tensor,
        temperature: float = 0.0
    ) -> int:
        output = self.forward(board_state)
        logits = output["policy_logits"].squeeze(0)

        if temperature == 0:
            return logits.argmax().item()

        probs = F.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()
