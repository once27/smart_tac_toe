"""
Minimax with Alpha-Beta Pruning

This is the OPTIMAL Tic Tac Toe player.
Your Transformer should aim to never lose against this.
"""

from typing import Dict, Tuple
from game.board import TicTacToeBoard, Player, GameResult


class MinimaxAgent:
    def __init__(self):
        self.cache: Dict[Tuple, float] = {}
        self.nodes_evaluated = 0

    def get_move(self, board: TicTacToeBoard) -> int:
        """Return the optimal move for the current player."""
        self.nodes_evaluated = 0
        best_move = -1

        is_maximizing = board.current_player == Player.X
        best_value = float("-inf") if is_maximizing else float("inf")

        for move in board.get_legal_moves():
            board.make_move(move)
            value = self._minimax(
                board,
                alpha=float("-inf"),
                beta=float("inf"),
                is_maximizing=not is_maximizing
            )
            board.undo_move()

            if is_maximizing and value > best_value:
                best_value = value
                best_move = move
            elif not is_maximizing and value < best_value:
                best_value = value
                best_move = move

        return best_move

    def get_move_scores(self, board: TicTacToeBoard) -> Dict[int, float]:
        """
        Return minimax score for each legal move.
        Used to create SOFT policy targets.
        """
        scores = {}
        is_maximizing = board.current_player == Player.X

        for move in board.get_legal_moves():
            board.make_move(move)
            scores[move] = self._minimax(
                board,
                alpha=float("-inf"),
                beta=float("inf"),
                is_maximizing=not is_maximizing
            )
            board.undo_move()

        return scores

    def _minimax(
        self,
        board: TicTacToeBoard,
        alpha: float,
        beta: float,
        is_maximizing: bool
    ) -> float:
        self.nodes_evaluated += 1

        # Cache lookup
        key = (tuple(board.state), is_maximizing)
        if key in self.cache:
            return self.cache[key]

        # Terminal state
        result = board.get_result()
        if result != GameResult.ONGOING:
            value = {
                GameResult.X_WINS: 1.0,
                GameResult.O_WINS: -1.0,
                GameResult.DRAW: 0.0
            }[result]
            self.cache[key] = value
            return value

        if is_maximizing:
            value = float("-inf")
            for move in board.get_legal_moves():
                board.make_move(move)
                value = max(
                    value,
                    self._minimax(board, alpha, beta, False)
                )
                board.undo_move()
                alpha = max(alpha, value)
                if beta <= alpha:
                    break
        else:
            value = float("inf")
            for move in board.get_legal_moves():
                board.make_move(move)
                value = min(
                    value,
                    self._minimax(board, alpha, beta, True)
                )
                board.undo_move()
                beta = min(beta, value)
                if beta <= alpha:
                    break

        self.cache[key] = value
        return value
