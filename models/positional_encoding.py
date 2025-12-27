"""
Positional Encoding modules.

These modules inject position information into token embeddings.
"""

import torch
import torch.nn as nn
class LearnedPositionalEncoding(nn.Module):
    """
    Learned positional embeddings.

    Best choice for fixed-size inputs like Tic Tac Toe (9 positions).
    """

    def __init__(
        self,
        d_model: int,
        max_len: int = 9,
        dropout: float = 0.1
    ):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.position_embedding = nn.Embedding(max_len, d_model)

        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        """
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device)

        x = x + self.position_embedding(positions)
        return self.dropout(x)

class SpatialPositionalEncoding(nn.Module):
    """
    2D spatial positional encoding for Tic Tac Toe.

    Encodes:
    - Row
    - Column
    - Cell type (corner / edge / center)
    """

    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1
    ):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # split embedding space
        d_part = d_model // 4

        self.row_embed = nn.Embedding(3, d_part)
        self.col_embed = nn.Embedding(3, d_part)
        self.type_embed = nn.Embedding(3, d_part)
        self.pos_embed = nn.Embedding(9, d_model - 3 * d_part)

        # board geometry (fixed)
        self.register_buffer(
            "rows",
            torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
        )
        self.register_buffer(
            "cols",
            torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2])
        )
        self.register_buffer(
            "types",
            torch.tensor([0, 1, 0, 1, 2, 1, 0, 1, 0])  # corner, edge, center
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        """
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device)

        spatial = torch.cat([
            self.row_embed(self.rows[:seq_len]),
            self.col_embed(self.cols[:seq_len]),
            self.type_embed(self.types[:seq_len]),
            self.pos_embed(positions)
        ], dim=-1)

        x = x + spatial.unsqueeze(0)
        return self.dropout(x)
