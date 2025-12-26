from game.board import TicTacToeBoard
from game.minimax import MinimaxAgent

b = TicTacToeBoard()
agent = MinimaxAgent()

while not b.is_terminal():
    move = agent.get_move(b)
    b.make_move(move)
    print(b)
    print()

print("Result:", b.get_result())
