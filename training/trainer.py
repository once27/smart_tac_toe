import torch
import torch.nn.functional as F
from tqdm import tqdm

from training.data_generation import GameDataGenerator, create_dataloaders
from models.transformer import TicTacToeTransformer


class Trainer:
    def __init__(
        self,
        model,
        device="cuda",
        lr=3e-4,
        grad_clip=1.0
    ):
        self.device = device
        self.model = model.to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.grad_clip = grad_clip

    def train_epoch(self, dataloader):
        self.model.train()

        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_batches = 0

        for batch in tqdm(dataloader, desc="Training"):
            board = batch["board_state"].to(self.device)
            policy_target = batch["policy_target"].to(self.device)
            value_target = batch["value_target"].to(self.device)

            self.optimizer.zero_grad()

            out = self.model(board)
            policy_logits = out["policy_logits"]
            value_pred = out["value"]

            policy_loss, value_loss = self._compute_losses(
                board, policy_logits, policy_target, value_pred, value_target
            )

            loss = policy_loss + value_loss
            assert torch.isfinite(loss), "NaN detected in loss"

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            num_batches += 1

        return (
            total_policy_loss / num_batches,
            total_value_loss / num_batches
        )

    def _compute_losses(
        self,
        board,
        policy_logits,
        policy_target,
        value_pred,
        value_target
    ):
        # -------------------------------
        # POLICY LOSS (SAFE)
        # -------------------------------
        legal_mask = (board == 0).float()
        legal_counts = legal_mask.sum(dim=1)

        log_probs = F.log_softmax(policy_logits, dim=-1)

        log_probs = log_probs.masked_fill(legal_mask == 0, 0.0)
        policy_target = policy_target.masked_fill(legal_mask == 0, 0.0)

        non_terminal = legal_counts > 0

        if non_terminal.any():
            tgt = policy_target[non_terminal]
            logp = log_probs[non_terminal]

            tgt = tgt / (tgt.sum(dim=1, keepdim=True) + 1e-8)
            policy_loss = -(tgt * logp).sum(dim=1).mean()
        else:
            policy_loss = torch.tensor(0.0, device=self.device)

        # -------------------------------
        # VALUE LOSS (SAFE)
        # -------------------------------
        value_loss = F.mse_loss(value_pred, value_target)

        return policy_loss, value_loss


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = TicTacToeTransformer()
    trainer = Trainer(model, device=device)

    generator = GameDataGenerator()

    EPOCHS = 10
    GAMES_PER_EPOCH = 300
    BATCH_SIZE = 64

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")

        samples = generator.generate_optimal_games(GAMES_PER_EPOCH)
        train_loader, val_loader = create_dataloaders(
            samples, batch_size=BATCH_SIZE
        )

        train_p, train_v = trainer.train_epoch(train_loader)
        print(f"Train | Policy Loss: {train_p:.4f} | Value Loss: {train_v:.4f}")

        # -------------------------------
        # VALIDATION (reuse SAME logic)
        # -------------------------------
        model.eval()
        val_policy = 0.0
        val_value = 0.0
        n = 0

        with torch.no_grad():
            for batch in val_loader:
                board = batch["board_state"].to(device)
                policy_target = batch["policy_target"].to(device)
                value_target = batch["value_target"].to(device)

                out = model(board)
                policy_logits = out["policy_logits"]
                value_pred = out["value"]

                p_loss, v_loss = trainer._compute_losses(
                    board, policy_logits, policy_target, value_pred, value_target
                )

                val_policy += p_loss.item()
                val_value += v_loss.item()
                n += 1

        print(
            f"Val   | Policy Loss: {val_policy / n:.4f} "
            f"| Value Loss: {val_value / n:.4f}"
        )


if __name__ == "__main__":
    main()
