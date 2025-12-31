import torch
import torch.nn as nn
import torch.nn.functional as F


class TicTacToeLoss(nn.Module):


    def __init__(self, policy_weight=1.0, value_weight=1.0):
        super().__init__()
        self.policy_weight = policy_weight
        self.value_weight = value_weight

    def forward(
        self,
        policy_logits,
        policy_target,
        value_pred,
        value_target,
        board_state
    ):
        device = policy_logits.device

        # VALUE LOSS (always valid)
        value_loss = F.mse_loss(value_pred, value_target)

        # POLICY LOSS 
        legal_mask = (board_state == 0)

        # mask targets & logits
        masked_targets = policy_target * legal_mask
        masked_logits = policy_logits.masked_fill(~legal_mask, -1e9)

        # sum of target mass per sample
        target_mass = masked_targets.sum(dim=1)

        # only samples with supervision
        valid = target_mass > 0

        if not valid.any():
            #  explicitly zero policy loss
            policy_loss = torch.zeros((), device=device)
        else:
            targets = masked_targets[valid]
            logits = masked_logits[valid]

            targets = targets / targets.sum(dim=1, keepdim=True)
            log_probs = F.log_softmax(logits, dim=-1)

            policy_loss = -(targets * log_probs).sum(dim=1).mean()

        # TOTAL LOSS

        total_loss = (
            self.policy_weight * policy_loss +
            self.value_weight * value_loss
        )

        return {
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "total_loss": total_loss
        }
