import torch
from tqdm import tqdm
import sys

sys.path.insert(0, '.')

from training.loss_functions import TicTacToeLoss
from training.data_generation import GameDataGenerator, create_dataloaders
from models.transformer import TicTacToeTransformer
from game.board import TicTacToeBoard, Player, GameResult
from game.minimax import MinimaxAgent


class Trainer:
    def __init__(self, model, device="cuda", lr=1e-3, grad_clip=1.0):
        self.device = device
        self.model = model.to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.grad_clip = grad_clip
        self.criterion = TicTacToeLoss()
        self.minimax = MinimaxAgent()

    def train_epoch(self, dataloader, epoch):
        self.model.train()
        total_policy = 0.0
        total_value = 0.0
        total_loss = 0.0
        batches = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
        for batch in pbar:
            board = batch["board_state"].to(self.device)
            policy_target = batch["policy_target"].to(self.device)
            value_target = batch["value_target"].to(self.device)

            self.optimizer.zero_grad()
            out = self.model(board)

            losses = self.criterion(
                policy_logits=out["policy_logits"],
                policy_target=policy_target,
                value_pred=out["value"],
                value_target=value_target,
                board_state=board
            )

            loss = losses["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

            total_policy += losses["policy_loss"].item()
            total_value += losses["value_loss"].item()
            total_loss += loss.item()
            batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'policy': f'{losses["policy_loss"].item():.4f}',
                'value': f'{losses["value_loss"].item():.4f}'
            })

        avg_policy = total_policy / batches
        avg_value = total_value / batches
        avg_loss = total_loss / batches
        
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Policy Loss: {avg_policy:.4f}")
        print(f"  Value Loss:  {avg_value:.4f}")
        print(f"  Total Loss:  {avg_loss:.4f}")
        
        return avg_loss

    @torch.no_grad()
    def evaluate_vs_minimax(self, num_games=50):
        """Evaluate model against minimax"""
        self.model.eval()
        
        def to_model_board(board_state, player):
            if player == Player.X:
                return board_state.copy()
            canon = board_state.copy()
            canon[board_state == Player.X] = Player.O
            canon[board_state == Player.O] = Player.X
            return canon
        
        results = {
            'X_wins': 0, 'X_draws': 0, 'X_losses': 0,
            'O_wins': 0, 'O_draws': 0, 'O_losses': 0
        }
        
        print("  Testing as X...", end=" ", flush=True)
        for _ in range(num_games):
            board = TicTacToeBoard()
            model_player = Player.X
            
            while not board.is_terminal():
                if board.current_player == model_player:
                    model_board = to_model_board(board.state, model_player)
                    state = torch.tensor(model_board, dtype=torch.long, 
                                       device=self.device).unsqueeze(0)
                    move = self.model.get_move(state, temperature=0.0)
                else:
                    move = self.minimax.get_move(board)
                board.make_move(move)
            
            result = board.get_result()
            if result == GameResult.DRAW:
                results['X_draws'] += 1
            elif result == GameResult.X_WINS:
                results['X_wins'] += 1
            else:
                results['X_losses'] += 1
        
        print("Done!")
        print("  Testing as O...", end=" ", flush=True)
        
        for _ in range(num_games):
            board = TicTacToeBoard()
            model_player = Player.O
            
            while not board.is_terminal():
                if board.current_player == model_player:
                    model_board = to_model_board(board.state, model_player)
                    state = torch.tensor(model_board, dtype=torch.long, 
                                       device=self.device).unsqueeze(0)
                    move = self.model.get_move(state, temperature=0.0)
                else:
                    move = self.minimax.get_move(board)
                board.make_move(move)
            
            result = board.get_result()
            if result == GameResult.DRAW:
                results['O_draws'] += 1
            elif result == GameResult.O_WINS:
                results['O_wins'] += 1
            else:
                results['O_losses'] += 1
        
        print("Done!")
        return results


def main():
    print("="*70)
    print("TRAINING TIC-TAC-TOE TRANSFORMER")
    print("="*70)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")

    # Create model with better architecture
    print("\nInitializing model...")
    model = TicTacToeTransformer(
        d_model=128,
        n_heads=4,
        n_layers=3,
        d_ff=256,
        dropout=0.1
    )
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    # Create trainer
    trainer = Trainer(model, device=device, lr=1e-3)
    generator = GameDataGenerator()

    # Training config
    EPOCHS = 100
    GAMES_PER_EPOCH = 1000
    BATCH_SIZE = 256
    EXPLORATION_RATE = 0.05

    print(f"\nTraining Configuration:")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Games per epoch: {GAMES_PER_EPOCH}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Exploration rate: {EXPLORATION_RATE}")
    print(f"  Estimated samples per epoch: ~{GAMES_PER_EPOCH * 7}")
    print()

    best_loss_rate = 1.0

    for epoch in range(1, EPOCHS + 1):
        print(f"\n{'='*70}")
        print(f"EPOCH {epoch}/{EPOCHS}")
        print(f"{'='*70}")
        
        # Generate training data
        print(f"Generating {GAMES_PER_EPOCH} games...")
        samples = generator.generate_optimal_games(
            GAMES_PER_EPOCH,
            exploration_rate=EXPLORATION_RATE
        )
        print(f"Generated {len(samples)} training samples")

        train_loader, _ = create_dataloaders(
            samples,
            batch_size=BATCH_SIZE,
            train_ratio=0.95
        )

        # Train
        avg_loss = trainer.train_epoch(train_loader, epoch)

        # Evaluate every 10 epochs
        if epoch % 10 == 0:
            print("\n" + "-"*70)
            print("EVALUATION vs MINIMAX")
            print("-"*70)
            
            results = trainer.evaluate_vs_minimax(num_games=50)
            
            total_losses = results['X_losses'] + results['O_losses']
            loss_rate = total_losses / 100
            
            print(f"\nResults playing as X:")
            print(f"  Wins:   {results['X_wins']}")
            print(f"  Draws:  {results['X_draws']}")
            print(f"  Losses: {results['X_losses']}")
            
            print(f"\nResults playing as O:")
            print(f"  Wins:   {results['O_wins']}")
            print(f"  Draws:  {results['O_draws']}")
            print(f"  Losses: {results['O_losses']}")
            
            print(f"\nOverall Performance:")
            print(f"  Total games: 100")
            print(f"  Total losses: {total_losses}")
            print(f"  Loss rate: {loss_rate:.1%}")
            
            if loss_rate < best_loss_rate:
                best_loss_rate = loss_rate
                torch.save(model.state_dict(), "model_best.pt")
                print(f"\n✓ New best model saved! (loss rate: {loss_rate:.1%})")
        
        # Save checkpoint every epoch
        torch.save(model.state_dict(), "model.pt")
        
        # Early stopping
        if epoch % 10 == 0 and best_loss_rate == 0.0:
            print("\n" + "="*70)
            print("🎉 PERFECT PLAY ACHIEVED!")
            print("="*70)
            break

    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print(f"Best loss rate achieved: {best_loss_rate:.1%}")
    print("="*70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()