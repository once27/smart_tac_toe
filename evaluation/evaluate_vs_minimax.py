"""
Comprehensive evaluation against Minimax - FIXED VERSION

Run this to test your trained model thoroughly.
"""

import torch
import argparse
from collections import Counter
import numpy as np

from game.board import TicTacToeBoard, Player, GameResult
from game.minimax import MinimaxAgent
from config.model_config import create_model, BEST_MODEL_PATH


def canonicalize_for_model(board_state: np.ndarray, player: Player) -> np.ndarray:
    """Convert board to model's perspective"""
    if player == Player.X:
        return board_state.copy()
    
    canon = board_state.copy()
    canon[board_state == Player.X] = Player.O
    canon[board_state == Player.O] = Player.X
    return canon


@torch.no_grad()
def play_game(model, model_player: Player, device: str, verbose: bool = False) -> GameResult:
    """Play one game between model and minimax"""
    board = TicTacToeBoard()
    minimax = MinimaxAgent()
    model.eval()
    
    if verbose:
        print(f"\nGame: Model as {model_player.name}")
    
    while not board.is_terminal():
        if board.current_player == model_player:
            # Model's turn
            canon_board = canonicalize_for_model(board.state, model_player)
            state = torch.tensor(canon_board, dtype=torch.long, device=device).unsqueeze(0)
            move = model.get_move(state, temperature=0.0)
            
            if verbose:
                print(f"  Model plays: {move}")
        else:
            # Minimax's turn
            move = minimax.get_move(board)
            
            if verbose:
                print(f"  Minimax plays: {move}")
        
        if not board.make_move(move):
            print(f"ERROR: Illegal move {move}!")
            print(f"Board: {board.state}")
            return None
    
    if verbose:
        print(f"  Result: {board.get_result().name}")
    
    return board.get_result()


def evaluate(model, device: str, games: int = 100, verbose: bool = False):
    """Comprehensive evaluation"""
    results = {'X': Counter(), 'O': Counter()}
    
    print(f"\n{'='*70}")
    print(f"EVALUATING MODEL vs MINIMAX ({games} games per position)")
    print(f"{'='*70}\n")
    
    # Test as X
    print(f"Testing as X (first player)...")
    for i in range(games):
        if verbose or (i + 1) % 20 == 0:
            print(f"  Game {i+1}/{games}")
        
        result = play_game(model, Player.X, device, verbose=verbose)
        if result:
            results['X'][result] += 1
    
    # Test as O
    print(f"\nTesting as O (second player)...")
    for i in range(games):
        if verbose or (i + 1) % 20 == 0:
            print(f"  Game {i+1}/{games}")
        
        result = play_game(model, Player.O, device, verbose=verbose)
        if result:
            results['O'][result] += 1
    
    return results


def print_results(results: dict, games: int):
    """Pretty print results"""
    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}\n")
    
    print("Playing as X (first player):")
    print(f"  Wins:   {results['X'][GameResult.X_WINS]:4d} ({results['X'][GameResult.X_WINS]/games*100:5.1f}%)")
    print(f"  Draws:  {results['X'][GameResult.DRAW]:4d} ({results['X'][GameResult.DRAW]/games*100:5.1f}%)")
    print(f"  Losses: {results['X'][GameResult.O_WINS]:4d} ({results['X'][GameResult.O_WINS]/games*100:5.1f}%) {'⚠️' if results['X'][GameResult.O_WINS] > 0 else '✓'}")
    
    print("\nPlaying as O (second player):")
    print(f"  Wins:   {results['O'][GameResult.O_WINS]:4d} ({results['O'][GameResult.O_WINS]/games*100:5.1f}%)")
    print(f"  Draws:  {results['O'][GameResult.DRAW]:4d} ({results['O'][GameResult.DRAW]/games*100:5.1f}%)")
    print(f"  Losses: {results['O'][GameResult.X_WINS]:4d} ({results['O'][GameResult.X_WINS]/games*100:5.1f}%) {'⚠️' if results['O'][GameResult.X_WINS] > 0 else '✓'}")
    
    total_losses = results['X'][GameResult.O_WINS] + results['O'][GameResult.X_WINS]
    total_draws = results['X'][GameResult.DRAW] + results['O'][GameResult.DRAW]
    total_games = games * 2
    
    print(f"\n{'─'*70}")
    print("OVERALL STATISTICS")
    print(f"{'─'*70}")
    print(f"Total games:  {total_games}")
    print(f"Total draws:  {total_draws} ({total_draws/total_games*100:5.1f}%)")
    print(f"Total losses: {total_losses} ({total_losses/total_games*100:5.1f}%)")
    
    print(f"\n{'='*70}")
    if total_losses == 0:
        print("✅ SUCCESS: Model NEVER loses!")
        print("   Model plays optimally against perfect opponent.")
    else:
        print(f"⚠️  FAILURE: Model loses {total_losses/total_games*100:.1f}% of games")
        print("   Model needs more training or architecture improvements.")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Tic-Tac-Toe model")
    parser.add_argument('--model', default=BEST_MODEL_PATH, help='Model checkpoint path')
    parser.add_argument('--games', type=int, default=100, help='Games per position')
    parser.add_argument('--verbose', action='store_true', help='Show each move')
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    # Load model
    print(f"\nLoading model from {args.model}...")
    try:
        model = create_model()
        checkpoint = torch.load(args.model, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        print("✓ Model loaded")
        print(f"✓ Parameters: {model.count_parameters():,}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        exit(1)
    
    # Evaluate
    results = evaluate(model, device, games=args.games, verbose=args.verbose)
    print_results(results, args.games)