import torch
from models.transformer import TicTacToeTransformer

model = TicTacToeTransformer()

board = torch.zeros(1, 9, dtype=torch.long)

out = model(board)

assert torch.isfinite(out["policy_logits"]).all()
assert torch.isfinite(out["value"]).all()      
