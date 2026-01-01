"""
Loss functions - FIXED to prevent NaN

Key fixes:
1. Handle empty policy targets gracefully
2. Normalize targets before computing loss
3. Add numerical stability
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TicTacToeLoss(nn.Module):
    """
    Combined policy + value loss.
    
    Policy: Cross-entropy with soft targets
    Value: MSE regression
    """

    def __init__(self, policy_weight=1.0, value_weight=0.5):
        super().__init__()
        self.policy_weight = policy_weight
        self.value_weight = value_weight

    def forward(
        self,
        policy_logits: torch.Tensor,   # (batch, 9)
        policy_target: torch.Tensor,   # (batch, 9) - soft targets
        value_pred: torch.Tensor,      # (batch, 1)
        value_target: torch.Tensor,    # (batch, 1)
        board_state: torch.Tensor      # (batch, 9) - for masking
    ) -> dict:
        """
        Compute combined loss.
        
        Returns dict with individual losses for monitoring.
        """
        device = policy_logits.device
        batch_size = policy_logits.size(0)

        # ============================================================
        # VALUE LOSS (always valid)
        # ============================================================
        value_loss = F.mse_loss(value_pred, value_target)

        # ============================================================
        # POLICY LOSS (requires careful handling)
        # ============================================================
        
        # Only consider legal moves
        legal_mask = (board_state == 0)  # (batch, 9)
        
        # Mask targets and logits
        masked_targets = policy_target * legal_mask.float()
        masked_logits = policy_logits.clone()
        masked_logits[~legal_mask] = -1e9  # Mask illegal moves
        
        # Check which samples have valid targets
        target_sum = masked_targets.sum(dim=1)  # (batch,)
        valid_samples = target_sum > 1e-6  # Samples with non-zero targets
        
        if not valid_samples.any():
            # No valid policy targets in this batch
            policy_loss = torch.tensor(0.0, device=device, requires_grad=True)
        else:
            # Normalize targets to sum to 1
            normalized_targets = masked_targets[valid_samples]
            normalized_targets = normalized_targets / normalized_targets.sum(dim=1, keepdim=True)
            
            # Get log probabilities
            log_probs = F.log_softmax(masked_logits[valid_samples], dim=-1)
            
            # Cross-entropy: -sum(target * log_prob)
            policy_loss = -(normalized_targets * log_probs).sum(dim=-1).mean()

        # ============================================================
        # COMBINED LOSS
        # ============================================================
        total_loss = (
            self.policy_weight * policy_loss +
            self.value_weight * value_loss
        )

        return {
            "total_loss": total_loss,
            "policy_loss": policy_loss.detach(),  # For logging
            "value_loss": value_loss.detach()
        }