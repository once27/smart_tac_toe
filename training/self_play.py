"""
AlphaZero-style self-play (minimal, stable version)

- No Minimax
- No full MCTS (overkill for TTT)
- Uses value-guided policy improvement
- Canonicalized everywhere (model always plays as X)

This file is SELF-CONTAINED.
"""

import numpy as np
import torch
from typing import List, Dict

from game.board import TicTacToeBoard, Player, GameResult


# ============================================================
# CANONICALIZATION
# ============================================================

def canonicalize(board_state: np.ndarray, player: Player) -> np.ndarray:
    """
    Canonicalize board so CURRENT PLAYER is always X.
    """
    if player == Player.X:
        return board_state.copy()

    canon = board_state.copy()
    canon[board_state == Player.X] = Player.O
    canon[board_state == Player.O] = Player.X
    return canon


# ============================================================
# POLICY IMPROVEMENT (SEARCH)
# ============================================================

@torch.no_grad()
def improved_policy(
    model,
    board: TicTacToeBoard,
    device: str,
    temperature: float = 1.0
) -> np.ndarray:
    """
    One-step value-guided policy improvement.

    Returns a probability distribution over 9 moves.
    """
    legal_moves = board.get_legal_moves()
    values = []

    for move in legal_moves:
        b = board.copy()
        b.make_move(move)

        canon_state = canonicalize(b.state, b.current_player)
        state = torch.tensor(
            canon_state, dtype=torch.long, device=device
        ).unsqueeze(0)

        value = model(state)["value"].item()
        values.append(value)

    values = np.array(values, dtype=np.float32)

    # softmax over values
    values /= temperature
    values -= values.max()
    probs = np.exp(values)
    probs /= probs.sum()

    policy = np.zeros(9, dtype=np.float32)
    for m, p in zip(legal_moves, probs):
        policy[m] = p

    return policy


# ============================================================
# SELF-PLAY GAME
# ============================================================

@torch.no_grad()
def self_play_game(model, device: str) -> List[Dict]:
    """
    Play one self-play game using improved policy.
    Returns trajectory of (state, policy, player).
    """
    board = TicTacToeBoard()
    trajectory = []

    while not board.is_terminal():
        policy = improved_policy(model, board, device)

        move = np.random.choice(9, p=policy)

        trajectory.append({
            "state": board.state.copy(),
            "player": board.current_player,
            "policy": policy
        })

        board.make_move(move)

    return trajectory, board.get_result()


# ============================================================
# SELF-PLAY SAMPLE GENERATOR
# ============================================================

def generate_self_play_samples(
    model,
    device: str,
    games: int = 500
):
    """
    Generate training samples from self-play.
    Output format matches your training pipeline.
    """
    samples = []

    for _ in range(games):
        trajectory, result = self_play_game(model, device)

        for step in trajectory:
            state = step["state"]
            player = step["player"]
            policy = step["policy"]

            # value from CURRENT PLAYER perspective
            if result == GameResult.DRAW:
                value = 0.0
            elif result == GameResult.X_WINS:
                value = 1.0 if player == Player.X else -1.0
            else:
                value = 1.0 if player == Player.O else -1.0

            canon_state = canonicalize(state, player)

            samples.append({
                "board_state": canon_state,
                "policy_target": policy,
                "value_target": value
            })

    return samples
