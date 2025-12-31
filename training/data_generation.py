from dataclasses import dataclass
import numpy as np
import random
from typing import List, Dict, Tuple

import torch
from torch.utils.data import Dataset, DataLoader

from game.board import TicTacToeBoard, Player, GameResult
from game.minimax import MinimaxAgent
from config.model_config import MODEL_CONFIG




# DATA STRUCTURE

@dataclass
class TrainingSample:
    board_state: np.ndarray
    policy_target: np.ndarray
    value_target: float


# CANONICALIZATION

def canonicalize_board(board_state: np.ndarray, player: Player):
    """
    Canonicalize board so current player is always X.
    Returns: (canonical_board, sign_multiplier)
    """
    if player == Player.X:
        return board_state.copy(), 1.0

    # Swap X <-> O
    canon = board_state.copy()
    canon[board_state == Player.X] = Player.O
    canon[board_state == Player.O] = Player.X
    return canon, -1.0


# DATA GENERATOR

class GameDataGenerator:
    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)
        self.minimax = MinimaxAgent()

    def _value_from_result(self, result: GameResult) -> float:
        """Get value from X's perspective."""
        if result == GameResult.DRAW:
            return 0.0
        if result == GameResult.X_WINS:
            return 1.0
        if result == GameResult.O_WINS:
            return -1.0
        raise ValueError("Invalid result")

    def _scores_to_policy(
        self,
        scores: Dict[int, float],
        temperature: float = None
    ) -> np.ndarray:
        """
        Convert minimax scores to policy distribution.
        Higher scores = higher probability.
        """
        # Import config here to avoid circular dependency
        try:
            from config.model_config import TRAINING_CONFIG
            if temperature is None:
                temperature = TRAINING_CONFIG['policy_temperature']
        except ImportError:
            if temperature is None:
                temperature = 0.1  # Default if config not available
        """
        Convert minimax scores to policy distribution.
        Higher scores = higher probability.
        """
        policy = np.zeros(9, dtype=np.float32)
        
        if not scores:
            return policy

        moves = list(scores.keys())
        values = np.array([scores[m] for m in moves], dtype=np.float32)

        # Apply temperature and softmax
        values = values / temperature
        exp_vals = np.exp(values - values.max())
        probs = exp_vals / exp_vals.sum()

        for m, p in zip(moves, probs):
            policy[m] = p

        return policy

    def generate_optimal_games(
        self,
        num_games: int,
        exploration_rate: float = 0.1
    ) -> List[TrainingSample]:
        """
        Generate games with minimax play.
        All data is canonicalized so model always plays as X.
        """
        samples: List[TrainingSample] = []

        for _ in range(num_games):
            board = TicTacToeBoard()
            history = []

            while not board.is_terminal():
                # Get minimax scores from current player's perspective
                scores = self.minimax.get_move_scores(board)

                history.append({
                    'state': board.state.copy(),
                    'player': board.current_player,
                    'scores': scores
                })

                # Choose move
                if random.random() < exploration_rate:
                    move = random.choice(list(scores.keys()))
                else:
                    # Best move for current player
                    if board.current_player == Player.X:
                        move = max(scores, key=scores.get)
                    else:
                        move = min(scores, key=scores.get)

                board.make_move(move)

            # Get final result
            result = board.get_result()
            base_value = self._value_from_result(result)

            # Process each state in the game
            for record in history:
                state = record['state']
                player = record['player']
                scores = record['scores']

                # Canonicalize board (current player becomes X)
                canon_state, sign = canonicalize_board(state, player)

                # Canonicalize value (from current player's perspective)
                value = base_value * sign

                # minimax scores are from X's perspective
                if player == Player.O:
                    # Flip scores: good for X becomes bad for O
                    canon_scores = {m: -s for m, s in scores.items()}
                else:
                    canon_scores = scores.copy()

                # Convert to policy
                policy = self._scores_to_policy(canon_scores)

                samples.append(
                    TrainingSample(
                        board_state=canon_state,
                        policy_target=policy,
                        value_target=value
                    )
                )

        return samples


# DATASET and LOADERS
class TicTacToeDataset(Dataset):
    def __init__(self, samples: List[TrainingSample]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "board_state": torch.tensor(s.board_state, dtype=torch.long),
            "policy_target": torch.tensor(s.policy_target, dtype=torch.float32),
            "value_target": torch.tensor([s.value_target], dtype=torch.float32),
        }


def create_dataloaders(
    samples: List[TrainingSample],
    batch_size: int = 128,
    train_ratio: float = 0.8
):
    random.shuffle(samples)
    split = int(len(samples) * train_ratio)

    return (
        DataLoader(
            TicTacToeDataset(samples[:split]),
            batch_size=batch_size,
            shuffle=True
        ),
        DataLoader(
            TicTacToeDataset(samples[split:]),
            batch_size=batch_size,
            shuffle=False
        )
    )