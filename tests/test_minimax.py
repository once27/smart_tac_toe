from game.board import TicTacToeBoard, GameResult
from game.minimax import MinimaxAgent


def test_minimax_finds_win():
    board = TicTacToeBoard()
    board.make_move(0)
    board.make_move(4)
    board.make_move(1)
    board.make_move(8)

    agent = MinimaxAgent()
    move = agent.get_move(board)

    assert move == 2  # winning move


def test_minimax_blocks_loss():
    board = TicTacToeBoard()
    board.make_move(0)
    board.make_move(3)
    board.make_move(1)

    agent = MinimaxAgent()
    move = agent.get_move(board)

    assert move == 2  # block X win


def test_minimax_draw_from_empty():
    board = TicTacToeBoard()
    agent = MinimaxAgent()
    move = agent.get_move(board)

    assert move in range(9)
