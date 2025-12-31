"""
Evaluate trained model against Minimax.

"""

import torch
import argparse
from collections import Counter

from game.board import TicTacToeBoard, Player, GameResult
from game.minimax import MinimaxAgent
from config.model_config import create_model, BEST_MODEL_PATH


def to_model_board(board_state, player):
    """Convert real board to model perspective (model always plays as X)"""
    if player == Player.X:
        return board_state.copy()

    # Swap X <-> O
    canon = board_state.copy()
    canon[board_state == Player.X] = Player.O
    canon[board_state == Player.O] = Player.X
    return canon


@torch.no_grad()
def play_game(model, model_player: Player, device):
    """Play one game between model and minimax"""
    board = TicTacToeBoard()
    minimax = MinimaxAgent()
    model.eval()

    while not board.is_terminal():
        if board.current_player == model_player:
            # Model's turn
            model_board = to_model_board(board.state, model_player)
            state = torch.tensor(
                model_board,
                dtype=torch.long,
                device=device
            ).unsqueeze(0)
            move = model.get_move(state, temperature=0.0)
        else:
            # Minimax's turn
            move = minimax.get_move(board)

        if not board.make_move(move):
            print(f"ERROR: Invalid move {move}")
            return None

    return board.get_result()


def evaluate(model, device, games=50):
    """Evaluate model against minimax"""
    results = {
        "X": Counter(),
        "O": Counter()
    }

    print(f"Playing {games} games as X...", end=" ", flush=True)
    for _ in range(games):
        result = play_game(model, Player.X, device)
        if result:
            results["X"][result] += 1
    print("Done!")

    print(f"Playing {games} games as O...", end=" ", flush=True)
    for _ in range(games):
        result = play_game(model, Player.O, device)
        if result:
            results["O"][result] += 1
    print("Done!")

    return results


def print_results(results):
    """Print evaluation results"""
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    
    print("\nModel playing as X (goes first):")
    print(f"  Wins:   {results['X'][GameResult.X_WINS]:3d}")
    print(f"  Draws:  {results['X'][GameResult.DRAW]:3d}")
    print(f"  Losses: {results['X'][GameResult.O_WINS]:3d}")

    print("\nModel playing as O (goes second):")
    print(f"  Wins:   {results['O'][GameResult.O_WINS]:3d}")
    print(f"  Draws:  {results['O'][GameResult.DRAW]:3d}")
    print(f"  Losses: {results['O'][GameResult.X_WINS]:3d}")
    
    total_games = sum(results['X'].values()) + sum(results['O'].values())
    total_losses = results['X'][GameResult.O_WINS] + results['O'][GameResult.X_WINS]
    total_draws = results['X'][GameResult.DRAW] + results['O'][GameResult.DRAW]
    
    print("\n" + "="*70)
    print("OVERALL STATISTICS")
    print("="*70)
    print(f"  Total games:  {total_games}")
    print(f"  Total draws:  {total_draws} ({total_draws/total_games*100:5.1f}%)")
    print(f"  Total losses: {total_losses} ({total_losses/total_games*100:5.1f}%)")
    print("="*70)
    
    if total_losses == 0:
        print("\nSUCCESS: Model never loses!")
    else:
        print(f"\nModel loses {total_losses/total_games*100:.1f}% of games")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Tic-Tac-Toe model")
    parser.add_argument('--model', default=BEST_MODEL_PATH, help='Path to model checkpoint')
    parser.add_argument('--games', type=int, default=50, help='Games per position (X/O)')
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load model using config
    print(f"\nLoading model from {args.model}...")
    model = create_model()
    
    try:
        model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f" Error loading model: {e}")
        exit(1)

    model.to(device)
    model.eval()

    # Evaluate
    print(f"\nEvaluating with {args.games} games per position...")
    results = evaluate(model, device, games=args.games)
    print_results(results)