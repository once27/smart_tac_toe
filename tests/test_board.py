from game.board import TicTacToeBoard, GameResult

b = TicTacToeBoard()
b.make_move(0)
b.make_move(4)
b.make_move(3)
b.make_move(1)
b.make_move(6)

print(b)
assert b.get_result() == GameResult.X_WINS
print("Board engine works ")
