"""
Transformer model for Tic Tac Toe - FIXED VERSION

Key fixes:
1. Better initialization
2. Stronger policy head
3. Proper illegal move masking
4. Temperature-controlled sampling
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
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),  # GELU instead of ReLU - better for transformers
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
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
        # Pre-LN Self-Attention
        normed = self.norm1(x)
        attn_out, attn_weights = self.attention(normed, normed, normed, mask)
        x = x + self.dropout(attn_out)

        # Pre-LN Feed-Forward
        normed = self.norm2(x)
        x = x + self.dropout(self.feed_forward(normed))

        return x, attn_weights


class TicTacToeTransformer(nn.Module):
    """
    Complete Transformer for Tic Tac Toe - FIXED VERSION
    
    Input convention: board_state represents current player as X (canonical form)
    Output: Policy and value from current player's perspective
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.1,
        positional_encoding: str = "learned"
    ):
        super().__init__()
        self.d_model = d_model

        # Token embedding: 0=empty, 1=X (current player), 2=O (opponent)
        self.token_embed = nn.Embedding(3, d_model)

        # Positional encoding
        if positional_encoding == "spatial":
            self.pos_encode = SpatialPositionalEncoding(d_model, dropout)
        else:
            self.pos_encode = LearnedPositionalEncoding(d_model, 9, dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

        # STRONGER Policy head - more capacity for move selection
        self.policy_head = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1)
        )

        # Value head (global evaluation)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.Tanh()
        )

        self._init_weights()

    def _init_weights(self):
        """Careful initialization to prevent NaNs"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)  # Smaller gain
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        board_state: torch.Tensor,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            board_state: (batch, 9) with values {0,1,2}
                        1 = current player, 2 = opponent, 0 = empty
        
        Returns:
            policy_logits: (batch, 9) - logits for each position
            value: (batch, 1) - position evaluation in [-1, 1]
        """
        # Embed tokens
        x = self.token_embed(board_state)  # (batch, 9, d_model)
        x = self.pos_encode(x)

        attention_maps = []

        # Transformer layers
        for block in self.blocks:
            x, attn = block(x)
            if return_attention:
                attention_maps.append(attn)

        x = self.final_norm(x)

        # Policy: per-position logits
        policy_logits = self.policy_head(x).squeeze(-1)  # (batch, 9)

        # CRITICAL: Mask illegal moves BEFORE softmax
        illegal_mask = (board_state != 0)
        policy_logits = policy_logits.masked_fill(illegal_mask, -1e9)

        # Value: global evaluation
        pooled = x.mean(dim=1)  # Mean pooling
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
        """
        Get a move from the model.
        
        Args:
            board_state: (1, 9) canonical board
            temperature: 0 = greedy, >0 = stochastic
        """
        self.eval()
        output = self.forward(board_state)
        logits = output["policy_logits"].squeeze(0)

        if temperature == 0.0:
            # Greedy: pick highest logit
            return logits.argmax().item()
        else:
            # Stochastic sampling
            probs = F.softmax(logits / temperature, dim=-1)
            
            # Safety: if all probs are 0 (shouldn't happen), pick random legal move
            if probs.sum() == 0:
                legal_moves = (board_state.squeeze(0) == 0).nonzero(as_tuple=True)[0]
                return legal_moves[torch.randint(len(legal_moves), (1,))].item()
            
            return torch.multinomial(probs, 1).item()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)