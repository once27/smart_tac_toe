"""
Trainer for Tic-Tac-Toe Transformer - FIXED VERSION

Key improvements:
1. Proper canonicalization during evaluation
2. Learning rate scheduling
3. Better gradient monitoring
4. Early stopping logic
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from typing import Dict

from training.loss_functions import TicTacToeLoss
from models.transformer import TicTacToeTransformer
from game.board import TicTacToeBoard, Player, GameResult
from game.minimax import MinimaxAgent


class Trainer:
    """
    Handles training loop, evaluation, and checkpointing.
    """
    
    def __init__(
        self,
        model: TicTacToeTransformer,
        device: str = "cuda",
        lr: float = 1e-3,
        grad_clip: float = 1.0,
        policy_weight: float = 1.0,
        value_weight: float = 0.5
    ):
        self.device = device
        self.model = model.to(device)
        
        # Optimizer with weight decay
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=0.01,
            betas=(0.9, 0.999)
        )
        
        # Learning rate scheduler (cosine annealing)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=100,
            eta_min=1e-5
        )
        
        self.grad_clip = grad_clip
        self.criterion = TicTacToeLoss(policy_weight, value_weight)
        self.minimax = MinimaxAgent()
        
        # Training statistics
        self.epoch = 0
        self.best_loss_rate = 1.0
        self.gradient_norms = []

    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dict with average losses
        """
        self.model.train()
        self.epoch += 1
        
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_batches = 0
        
        # Progress bar
        pbar = tqdm(dataloader, desc=f"Epoch {self.epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            board = batch["board_state"].to(self.device)
            policy_target = batch["policy_target"].to(self.device)
            value_target = batch["value_target"].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(board)
            
            # Compute loss
            losses = self.criterion(
                policy_logits=output["policy_logits"],
                policy_target=policy_target,
                value_pred=output["value"],
                value_target=value_target,
                board_state=board
            )
            
            loss = losses["total_loss"]
            
            # Check for NaN
            if torch.isnan(loss):
                print(f"\n⚠️ NaN detected at batch {batch_idx}!")
                print(f"Policy logits: {output['policy_logits'][:2]}")
                print(f"Value: {output['value'][:2]}")
                continue
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.grad_clip
            )
            self.gradient_norms.append(grad_norm.item())
            
            self.optimizer.step()
            
            # Accumulate losses
            total_loss += loss.item()
            total_policy_loss += losses["policy_loss"].item()
            total_value_loss += losses["value_loss"].item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'policy': f'{losses["policy_loss"].item():.4f}',
                'value': f'{losses["value_loss"].item():.4f}',
                'grad': f'{grad_norm:.3f}'
            })
        
        # Step scheduler
        self.scheduler.step()
        
        # Average losses
        avg_metrics = {
            'loss': total_loss / num_batches,
            'policy_loss': total_policy_loss / num_batches,
            'value_loss': total_value_loss / num_batches,
            'lr': self.optimizer.param_groups[0]['lr'],
            'grad_norm': np.mean(self.gradient_norms[-100:]) if self.gradient_norms else 0
        }
        
        # Print summary
        print(f"\n{'='*70}")
        print(f"Epoch {self.epoch} Summary:")
        print(f"  Total Loss:  {avg_metrics['loss']:.4f}")
        print(f"  Policy Loss: {avg_metrics['policy_loss']:.4f}")
        print(f"  Value Loss:  {avg_metrics['value_loss']:.4f}")
        print(f"  Learning Rate: {avg_metrics['lr']:.6f}")
        print(f"  Avg Grad Norm: {avg_metrics['grad_norm']:.3f}")
        print(f"{'='*70}")
        
        return avg_metrics

    @torch.no_grad()
    def evaluate_vs_minimax(self, num_games: int = 50) -> Dict[str, int]:
        """
        Evaluate model by playing against Minimax.
        
        This is the TRUE test - model must never lose.
        
        Args:
            num_games: Games to play as each color
        
        Returns:
            Dict with wins/draws/losses for each color
        """
        self.model.eval()
        
        results = {
            'X_wins': 0, 'X_draws': 0, 'X_losses': 0,
            'O_wins': 0, 'O_draws': 0, 'O_losses': 0
        }
        
        print(f"\n{'='*70}")
        print("EVALUATION vs MINIMAX")
        print(f"{'='*70}")
        
        # Test as X (first player)
        print(f"\nPlaying {num_games} games as X (first)...", end=" ", flush=True)
        for _ in range(num_games):
            result = self._play_one_game(model_player=Player.X)
            if result == GameResult.DRAW:
                results['X_draws'] += 1
            elif result == GameResult.X_WINS:
                results['X_wins'] += 1
            else:
                results['X_losses'] += 1
        print("Done!")
        
        # Test as O (second player)
        print(f"Playing {num_games} games as O (second)...", end=" ", flush=True)
        for _ in range(num_games):
            result = self._play_one_game(model_player=Player.O)
            if result == GameResult.DRAW:
                results['O_draws'] += 1
            elif result == GameResult.O_WINS:
                results['O_wins'] += 1
            else:
                results['O_losses'] += 1
        print("Done!")
        
        # Print results
        print(f"\n{'─'*70}")
        print("Results as X (first player):")
        print(f"  Wins:   {results['X_wins']:3d}")
        print(f"  Draws:  {results['X_draws']:3d}")
        print(f"  Losses: {results['X_losses']:3d} {'⚠️' if results['X_losses'] > 0 else '✓'}")
        
        print(f"\nResults as O (second player):")
        print(f"  Wins:   {results['O_wins']:3d}")
        print(f"  Draws:  {results['O_draws']:3d}")
        print(f"  Losses: {results['O_losses']:3d} {'⚠️' if results['O_losses'] > 0 else '✓'}")
        
        total_losses = results['X_losses'] + results['O_losses']
        total_games = num_games * 2
        loss_rate = total_losses / total_games
        
        print(f"\n{'─'*70}")
        print(f"Overall: {total_losses}/{total_games} losses ({loss_rate:.1%})")
        
        if total_losses == 0:
            print("✓ PERFECT: Model never loses!")
        else:
            print(f"⚠️  Model loses {loss_rate:.1%} of games")
        
        print(f"{'='*70}\n")
        
        return results

    def _play_one_game(self, model_player: Player) -> GameResult:
        """
        Play one game: model vs minimax.
        
        CRITICAL: Must canonicalize board before passing to model!
        """
        board = TicTacToeBoard()
        
        while not board.is_terminal():
            if board.current_player == model_player:
                # Model's turn - CANONICALIZE FIRST
                canon_board = self._canonicalize_for_model(
                    board.state,
                    board.current_player
                )
                
                state_tensor = torch.tensor(
                    canon_board,
                    dtype=torch.long,
                    device=self.device
                ).unsqueeze(0)
                
                move = self.model.get_move(state_tensor, temperature=0.0)
                
            else:
                # Minimax's turn
                move = self.minimax.get_move(board)
            
            # Make move
            if not board.make_move(move):
                print(f"\n⚠️ ILLEGAL MOVE: {move}")
                print(f"Board: {board.state}")
                print(f"Legal moves: {board.get_legal_moves()}")
                raise ValueError("Model made illegal move!")
        
        return board.get_result()

    def _canonicalize_for_model(
        self,
        board_state: np.ndarray,
        current_player: Player
    ) -> np.ndarray:
        """
        Convert board to model's perspective (always plays as X).
        
        This is CRITICAL for correct inference.
        """
        if current_player == Player.X:
            return board_state.copy()
        
        # Current player is O, swap X and O
        canon = board_state.copy()
        canon[board_state == Player.X] = Player.O
        canon[board_state == Player.O] = Player.X
        return canon

    def save_checkpoint(self, path: str, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_loss_rate': self.best_loss_rate
        }
        torch.save(checkpoint, path)
        
        if is_best:
            print(f"✓ Saved best model to {path}")
        else:
            print(f"✓ Saved checkpoint to {path}")

    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_loss_rate = checkpoint['best_loss_rate']
        print(f"✓ Loaded checkpoint from epoch {self.epoch}")