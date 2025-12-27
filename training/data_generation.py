from dataclasses import dataclass
import numpy as np
import random
from typing import List, Dict
from game.board import TicTacToeBoard, Player, GameResult
from game.minimax import MinimaxAgent
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple


@dataclass
class TrainingSample:
    board_state: np.ndarray      # shape (9,)
    policy_target: np.ndarray    # shape (9,)
    value_target: float          # in [-1, 1]

class GameDataGenerator:
    def __init__(self, seed: int = 42):
        random.seed(seed)
        self.minimax = MinimaxAgent()

    def _value_from_result(
        self,
        result: GameResult,
        player: Player
    ) -> float:
        if result == GameResult.DRAW:
            return 0.0
        if result == GameResult.X_WINS:
            return 1.0 if player == Player.X else -1.0
        if result == GameResult.O_WINS:
            return 1.0 if player == Player.O else -1.0

    def _scores_to_policy(
        self,
        scores: Dict[int, float],
        temperature: float = 0.5
    ) -> np.ndarray:
        policy = np.zeros(9, dtype=np.float32)

        moves = list(scores.keys())
        values = np.array([scores[m] for m in moves])

        # softmax with temperature
        values = values / temperature
        exp = np.exp(values - values.max())
        probs = exp / exp.sum()

        for m, p in zip(moves, probs):
            policy[m] = p

        return policy

    def generate_optimal_games(
        self,
        num_games: int,
        exploration_rate: float = 0.1
    ) -> List[TrainingSample]:

        samples: List[TrainingSample] = []

        for _ in range(num_games):
            board = TicTacToeBoard()
            history = []

            while not board.is_terminal():
                scores = self.minimax.get_move_scores(board)

                history.append((
                    board.state.copy(),
                    board.current_player,
                    scores
                ))

                # explore occasionally
                if random.random() < exploration_rate:
                    move = random.choice(list(scores.keys()))
                else:
                    move = max(scores, key=scores.get) \
                        if board.current_player == Player.X \
                        else min(scores, key=scores.get)

                board.make_move(move)

            result = board.get_result()

            # convert history → training samples
            for state, player, scores in history:
                value = self._value_from_result(result, player)
                policy = self._scores_to_policy(scores)

                samples.append(
                    TrainingSample(
                        board_state=state,
                        policy_target=policy,
                        value_target=value
                    )
                )

        return samples

class TicTacToeDataset(Dataset):
    """
    PyTorch Dataset wrapping TrainingSample objects.
    """

    def __init__(self, samples: List[TrainingSample]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        return {
            "board_state": torch.tensor(
                sample.board_state,
                dtype=torch.long
            ),
            "policy_target": torch.tensor(
                sample.policy_target,
                dtype=torch.float32
            ),
            "value_target": torch.tensor(
                [sample.value_target],
                dtype=torch.float32
            )
        }

def create_dataloaders(
    samples: List[TrainingSample],
    batch_size: int = 128,
    train_ratio: float = 0.8
    ) -> Tuple[DataLoader, DataLoader]:

    random.shuffle(samples)
    split_idx = int(len(samples) * train_ratio)

    train_samples = samples[:split_idx]
    val_samples = samples[split_idx:]

    train_loader = DataLoader(
        TicTacToeDataset(train_samples),
        batch_size=batch_size,
        shuffle=True
        )

    val_loader = DataLoader(
        TicTacToeDataset(val_samples),
        batch_size=batch_size,
        shuffle=False
        )

    return train_loader, val_loader
