import torch
import torch.nn as nn
import torch.nn.functional as F


class TicTacToeLoss(nn.Module):
    """
    Combined Policy + Value loss for Tic Tac Toe Transformer.

    - Policy loss is computed ONLY on non-terminal states
    - Illegal moves are masked out
    - Targets are renormalized safely
    """

    def __init__(self, policy_weight: float = 1.0, value_weight: float = 1.0):
        super().__init__()
        self.policy_weight = policy_weight
        self.value_weight = value_weight

    def forward(
        self,
        policy_logits: torch.Tensor,   # (batch, 9)
        policy_target: torch.Tensor,   # (batch, 9)
        value_pred: torch.Tensor,      # (batch, 1)
        value_target: torch.Tensor,    # (batch, 1)
        board_state: torch.Tensor      # (batch, 9)
    ):
        device = policy_logits.device

        # --------------------------------------------------
        # LEGAL MOVE MASK
        # --------------------------------------------------
        legal_mask = (board_state == 0).float()        # (batch, 9)
        legal_counts = legal_mask.sum(dim=1)           # (batch,)

        # --------------------------------------------------
        # POLICY LOSS (ONLY FOR NON-TERMINAL STATES)
        # --------------------------------------------------
        policy_loss = torch.tensor(0.0, device=device)

        non_terminal_mask = legal_counts > 0

        if non_terminal_mask.any():
            # select only non-terminal samples
            logits = policy_logits[non_terminal_mask]
            targets = policy_target[non_terminal_mask]
            mask = legal_mask[non_terminal_mask]

            # log softmax
            log_probs = F.log_softmax(logits, dim=-1)

            # mask illegal moves
            log_probs = log_probs * mask
            targets = targets * mask

            # renormalize targets (safe)
            targets = targets / (targets.sum(dim=1, keepdim=True) + 1e-8)

            policy_loss = -(targets * log_probs).sum(dim=1).mean()

        # --------------------------------------------------
        # VALUE LOSS (ALWAYS DEFINED)
        # --------------------------------------------------
        value_loss = F.mse_loss(value_pred, value_target)

        # --------------------------------------------------
        # TOTAL LOSS
        # --------------------------------------------------
        total_loss = (
            self.policy_weight * policy_loss +
            self.value_weight * value_loss
        )

        return {
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "total_loss": total_loss
        }
