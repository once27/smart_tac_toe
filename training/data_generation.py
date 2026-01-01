"""
Data Generation for Tic-Tac-Toe Transformer
"""

from dataclasses import dataclass
import numpy as np
import random
from typing import List, Dict
import os

import torch
from torch.utils.data import Dataset, DataLoader

from game.board import TicTacToeBoard, Player, GameResult
from game.minimax import MinimaxAgent
from config.model_config import TRAINING_CONFIG


# ============================================================
# DATA STRUCTURE
# ============================================================

@dataclass
class TrainingSample:
    """Single training sample in canonical form"""
    board_state: np.ndarray     # (9,) - current player always as X
    policy_target: np.ndarray   # (9,) - soft policy from minimax
    value_target: float         # [-1, 1] from current player POV


# ============================================================
# CANONICALIZATION - THE CORE FIX
# ============================================================

def canonicalize_board(board_state: np.ndarray, player: Player) -> np.ndarray:
    """
    Convert board so CURRENT PLAYER is always X.
    
    This is crucial: model sees consistent representation.
    Model always thinks it's X.
    
    Args:
        board_state: Raw board (1=X, 2=O, 0=empty)
        player: Who's turn it is
    
    Returns:
        Canonical board where current player is 1, opponent is 2
    """
    if player == Player.X:
        # Already in canonical form
        return board_state.copy()
    
    # Player is O, so swap X and O
    canon = board_state.copy()
    canon[board_state == Player.X] = Player.O  # X becomes O
    canon[board_state == Player.O] = Player.X  # O becomes X
    return canon


def canonicalize_scores(
    scores: Dict[int, float],
    player: Player
) -> Dict[int, float]:
    """
    Convert minimax scores to current player perspective.
    
    Minimax returns scores from X's POV:
    - +1 = X wins
    - -1 = O wins
    
    We need scores from current player's POV:
    - +1 = I win
    - -1 = I lose
    """
    if player == Player.X:
        return scores.copy()
    
    # Flip scores for O
    return {move: -score for move, score in scores.items()}


# ============================================================
# DATA GENERATOR
# ============================================================

class GameDataGenerator:
    """Generate high-quality training data from minimax games"""
    
    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)
        self.minimax = MinimaxAgent()

    def _get_value_for_player(self, result: GameResult, player: Player) -> float:
        """
        Get game outcome value from player's perspective.
        
        Returns:
            +1.0 if player won
             0.0 if draw
            -1.0 if player lost
        """
        if result == GameResult.DRAW:
            return 0.0
        
        if result == GameResult.X_WINS:
            return 1.0 if player == Player.X else -1.0
        else:  # O wins
            return 1.0 if player == Player.O else -1.0

    def _scores_to_policy(
        self,
        scores: Dict[int, float],
        temperature: float = None
    ) -> np.ndarray:
        """
        Convert minimax scores into soft policy targets.
        
        Uses Boltzmann distribution to create training targets.
        Lower temperature = more peaked distribution.
        
        Args:
            scores: Dict mapping moves to minimax values
            temperature: Softmax temperature (from config if None)
        
        Returns:
            (9,) array with probability distribution
        """
        policy = np.zeros(9, dtype=np.float32)
        
        if not scores:
            return policy
        
        if temperature is None:
            temperature = TRAINING_CONFIG["policy_temperature"]
        
        moves = list(scores.keys())
        values = np.array([scores[m] for m in moves], dtype=np.float32)
        
        # Apply temperature
        values = values / temperature
        
        # Softmax (numerically stable)
        exp_values = np.exp(values - values.max())
        probs = exp_values / exp_values.sum()
        
        # Assign to policy
        for move, prob in zip(moves, probs):
            policy[move] = prob
        
        return policy

    def generate_optimal_games(
        self,
        num_games: int,
        exploration_rate: float = 0.1
    ) -> List[TrainingSample]:
        """
        Generate training samples from minimax self-play.
        
        Args:
            num_games: Number of games to play
            exploration_rate: Probability of random move (for diversity)
        
        Returns:
            List of training samples (typically 5-9 per game)
        """
        samples: List[TrainingSample] = []
        
        print(f"Generating {num_games} games with exploration_rate={exploration_rate}...")
        
        for game_idx in range(num_games):
            board = TicTacToeBoard()
            trajectory = []
            
            # Play one complete game
            while not board.is_terminal():
                # Get minimax analysis
                scores = self.minimax.get_move_scores(board)
                
                # Store state
                trajectory.append({
                    "state": board.state.copy(),
                    "player": board.current_player,
                    "scores": scores
                })
                
                # Choose move (mostly optimal, sometimes random)
                if random.random() < exploration_rate:
                    move = random.choice(list(scores.keys()))
                else:
                    # Pick best move for current player
                    if board.current_player == Player.X:
                        move = max(scores, key=scores.get)  # Maximize for X
                    else:
                        move = min(scores, key=scores.get)  # Minimize for O
                
                board.make_move(move)
            
            # Game finished - get result
            result = board.get_result()
            
            # Create training samples from trajectory
            for step in trajectory:
                state = step["state"]
                player = step["player"]
                scores = step["scores"]
                
                # CRITICAL FIX: Use minimax value of THIS POSITION, not game outcome
                # The game outcome is affected by exploration moves, creating contradictory labels
                # For example, empty board should always be 0.0 (draw), but if X wins due to
                # O's exploration mistake, the old code would label it as +1.0
                
                # Get the minimax value for the best move from this position
                if player == Player.X:
                    # X wants to maximize
                    value = max(scores.values())
                else:
                    # O wants to minimize (from X's POV), so flip the sign
                    value = -min(scores.values())
                
                # Canonicalize board (current player becomes X)
                canon_state = canonicalize_board(state, player)
                
                # Canonicalize scores (from current player's POV)
                canon_scores = canonicalize_scores(scores, player)
                
                # Convert scores to soft policy targets
                policy = self._scores_to_policy(canon_scores)
                
                samples.append(TrainingSample(
                    board_state=canon_state,
                    policy_target=policy,
                    value_target=value
                ))
            
            # Progress
            if (game_idx + 1) % 10000 == 0:
                print(f"  Generated {game_idx + 1}/{num_games} games ({len(samples)} samples)")
        
        print(f"✓ Generated {len(samples)} training samples from {num_games} games")
        
        # AUGMENT WITH SYMMETRIES for 8x more data
        print(f"\nAugmenting data with symmetries (rotations)...")
        augmented_samples = []
        for sample in samples:
            augmented_samples.extend(augment_with_symmetries(sample))
        
        print(f"✓ Augmented to {len(augmented_samples)} samples ({len(augmented_samples)/len(samples):.1f}x increase)")
        
        return augmented_samples


# ============================================================
# DATA AUGMENTATION (OPTIONAL BUT RECOMMENDED)
# ============================================================

def augment_with_symmetries(sample: TrainingSample) -> List[TrainingSample]:
    """
    Generate symmetric versions of a board position.
    
    Tic-tac-toe has 8 symmetries:
    - 4 rotations (0°, 90°, 180°, 270°)
    - 4 reflections
    
    This increases dataset size 8x and helps model learn symmetry.
    """
    # Rotation and reflection matrices for 3x3 grid
    def rotate_90(board):
        grid = board.reshape(3, 3)
        rotated = np.rot90(grid)
        return rotated.flatten()
    
    def reflect_horizontal(board):
        grid = board.reshape(3, 3)
        reflected = np.fliplr(grid)
        return reflected.flatten()
    
    augmented = [sample]  # Original
    
    board = sample.board_state
    policy = sample.policy_target.reshape(3, 3)
    value = sample.value_target
    
    # 3 more rotations
    for _ in range(3):
        board = rotate_90(board)
        policy = np.rot90(policy)
        augmented.append(TrainingSample(
            board_state=board.copy(),
            policy_target=policy.flatten().copy(),
            value_target=value
        ))
    
    # TODO: Add reflections if desired
    
    return augmented


# ============================================================
# DISK STORAGE
# ============================================================

def save_samples(samples: List[TrainingSample], path: str):
    """Save samples to compressed numpy file"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    boards = np.stack([s.board_state for s in samples])
    policies = np.stack([s.policy_target for s in samples])
    values = np.array([s.value_target for s in samples], dtype=np.float32)
    
    np.savez_compressed(
        path,
        board_state=boards,
        policy_target=policies,
        value_target=values
    )
    print(f"✓ Saved {len(samples)} samples to {path}")


def load_samples(path: str):
    """Load samples from disk - returns numpy arrays directly to avoid memory explosion"""
    print(f"Loading data from {path}...")
    data = np.load(path)
    
    num_samples = len(data["board_state"])
    print(f"✓ Loaded {num_samples} samples from {path}")
    
    # Return the raw numpy data instead of creating individual objects
    # This avoids duplicating data in memory
    return data


# ============================================================
# PYTORCH DATASET
# ============================================================

class TicTacToeDiskDataset(Dataset):
    """Memory-efficient dataset that loads from disk"""
    
    def __init__(self, npz_path: str):
        data = np.load(npz_path)
        self.board = data["board_state"]
        self.policy = data["policy_target"]
        self.value = data["value_target"]
        
        print(f"Dataset loaded: {len(self.board)} samples")

    def __len__(self):
        return len(self.board)

    def __getitem__(self, idx):
        return {
            "board_state": torch.tensor(self.board[idx], dtype=torch.long),
            "policy_target": torch.tensor(self.policy[idx], dtype=torch.float32),
            "value_target": torch.tensor([self.value[idx]], dtype=torch.float32),
        }


def create_dataloaders(
    samples,
    batch_size: int = 512,
    train_ratio: float = 0.95
) -> tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders.
    
    Args:
        samples: Either List[TrainingSample] or numpy data dict from load_samples
        batch_size: Batch size for training
        train_ratio: Ratio of data to use for training
    
    Note: Validation set is small since we mainly evaluate via minimax games.
    """
    # Convert to in-memory datasets
    class InMemoryDataset(Dataset):
        def __init__(self, board, policy, value):
            self.board = board
            self.policy = policy
            self.value = value
        
        def __len__(self):
            return len(self.board)
        
        def __getitem__(self, idx):
            return {
                "board_state": torch.tensor(self.board[idx], dtype=torch.long),
                "policy_target": torch.tensor(self.policy[idx], dtype=torch.float32),
                "value_target": torch.tensor([self.value[idx]], dtype=torch.float32)
            }
    
    # Handle both list of samples and numpy data dict
    if isinstance(samples, list):
        # Old format: list of TrainingSample objects
        random.shuffle(samples)
        split_idx = int(len(samples) * train_ratio)
        
        train_samples = samples[:split_idx]
        val_samples = samples[split_idx:]
        
        train_board = np.stack([s.board_state for s in train_samples])
        train_policy = np.stack([s.policy_target for s in train_samples])
        train_value = np.array([s.value_target for s in train_samples])
        
        val_board = np.stack([s.board_state for s in val_samples])
        val_policy = np.stack([s.policy_target for s in val_samples])
        val_value = np.array([s.value_target for s in val_samples])
    else:
        # New format: numpy data dict (memory efficient)
        board = samples["board_state"]
        policy = samples["policy_target"]
        value = samples["value_target"]
        
        # Shuffle indices
        indices = np.arange(len(board))
        np.random.shuffle(indices)
        split_idx = int(len(board) * train_ratio)
        
        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]
        
        train_board = board[train_indices]
        train_policy = policy[train_indices]
        train_value = value[train_indices]
        
        val_board = board[val_indices]
        val_policy = policy[val_indices]
        val_value = value[val_indices]
    
    train_loader = DataLoader(
        InMemoryDataset(train_board, train_policy, train_value),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Use 0 for Windows, 2-4 for Linux
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        InMemoryDataset(val_board, val_policy, val_value),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, val_loader