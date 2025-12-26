"""
Tic Tac Toe Board Implementation

Board indexing:
 0 | 1 | 2
-----------
 3 | 4 | 5
-----------
 6 | 7 | 8

Cell values:
 0 = Empty
 1 = X
 2 = O
"""

import numpy as np
from enum import IntEnum
from typing import List, Optional


class Player(IntEnum):
    EMPTY = 0
    X = 1
    O = 2

    def opponent(self) -> "Player":
        return Player.O if self == Player.X else Player.X


class GameResult(IntEnum):
    ONGOING = 0
    X_WINS = 1
    O_WINS = 2
    DRAW = 3


class TicTacToeBoard:

    WIN_PATTERNS = [
        [0, 1, 2], [3, 4, 5], [6, 7, 8],   # rows
        [0, 3, 6], [1, 4, 7], [2, 5, 8],   # columns
        [0, 4, 8], [2, 4, 6]               # diagonals
    ]

    def __init__(self, state: Optional[np.ndarray] = None):
        if state is None:
            self.state = np.zeros(9, dtype=np.int8)
            self.current_player = Player.X
        else:
            self.state = state.copy()
            x_count = np.sum(self.state == Player.X)
            o_count = np.sum(self.state == Player.O)
            self.current_player = Player.X if x_count == o_count else Player.O

        self.move_history: List[int] = []

    def copy(self) -> "TicTacToeBoard":
        new_board = TicTacToeBoard(self.state)
        new_board.move_history = self.move_history.copy()
        return new_board

    def get_legal_moves(self) -> List[int]:
        return [i for i in range(9) if self.state[i] == Player.EMPTY]

    def make_move(self, position: int) -> bool:
        if position < 0 or position > 8:
            return False
        if self.state[position] != Player.EMPTY:
            return False
        if self.get_result() != GameResult.ONGOING:
            return False

        self.state[position] = self.current_player
        self.move_history.append(position)
        self.current_player = self.current_player.opponent()
        return True

    def undo_move(self) -> bool:
        if not self.move_history:
            return False

        pos = self.move_history.pop()
        self.state[pos] = Player.EMPTY
        self.current_player = self.current_player.opponent()
        return True

    def get_result(self) -> GameResult:
        for a, b, c in self.WIN_PATTERNS:
            if self.state[a] != Player.EMPTY and \
               self.state[a] == self.state[b] == self.state[c]:
                return GameResult.X_WINS if self.state[a] == Player.X else GameResult.O_WINS

        if Player.EMPTY not in self.state:
            return GameResult.DRAW

        return GameResult.ONGOING

    def is_terminal(self) -> bool:
        return self.get_result() != GameResult.ONGOING

    def __str__(self) -> str:
        symbols = {0: ".", 1: "X", 2: "O"}
        rows = []
        for i in range(3):
            row = " | ".join(symbols[self.state[i * 3 + j]] for j in range(3))
            rows.append(f" {row} ")
        return "\n-----------\n".join(rows)

    def __hash__(self) -> int:
        return hash(tuple(self.state))

    def __eq__(self, other) -> bool:
        return isinstance(other, TicTacToeBoard) and np.array_equal(self.state, other.state)
