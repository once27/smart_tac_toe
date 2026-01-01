"""
Play Tic-Tac-Toe against the trained model - FIXED VERSION

This demonstrates the model in action and should NEVER lose.
"""

import torch
import numpy as np
from typing import Optional

from game.board import TicTacToeBoard, Player, GameResult
from config.model_config import create_model, BEST_MODEL_PATH


def canonicalize_for_model(board_state: np.ndarray, player: Player) -> np.ndarray:
    """
    Convert board to model's perspective (model always plays as X).
    
    CRITICAL: Must use this before passing board to model!
    """
    if player == Player.X:
        return board_state.copy()
    
    # Swap X and O
    canon = board_state.copy()
    canon[board_state == Player.X] = Player.O
    canon[board_state == Player.O] = Player.X
    return canon


def print_board_beautiful(board: TicTacToeBoard):
    """Print beautiful board with colors and formatting"""
    symbols = {0: ' ', 1: 'X', 2: 'O'}
    
    print("\n" + "┌─────────────┐")
    for row in range(3):
        cells = []
        for col in range(3):
            pos = row * 3 + col
            val = board.state[pos]
            symbol = symbols[val]
            
            # Add color (if terminal supports it)
            if val == 1:  # X
                cells.append(f"\033[94m{symbol}\033[0m")  # Blue
            elif val == 2:  # O
                cells.append(f"\033[91m{symbol}\033[0m")  # Red
            else:
                cells.append(symbol)
        
        print(f"│  {cells[0]} │ {cells[1]} │ {cells[2]}  │")
        if row < 2:
            print("│ ───┼───┼─── │")
    print("└─────────────┘")


def print_position_guide():
    """Show position numbers"""
    print("\nPosition guide:")
    print("┌─────────────┐")
    print("│  0 │ 1 │ 2  │")
    print("│ ───┼───┼─── │")
    print("│  3 │ 4 │ 5  │")
    print("│ ───┼───┼─── │")
    print("│  6 │ 7 │ 8  │")
    print("└─────────────┘")


def get_human_move(board: TicTacToeBoard) -> int:
    """Get move from human player with validation"""
    legal_moves = board.get_legal_moves()
    
    while True:
        try:
            move = input(f"\nYour move (0-8): ").strip()
            
            if move.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Thanks for playing!")
                exit(0)
            
            move = int(move)
            
            if move not in range(9):
                print("❌ Invalid position! Must be 0-8")
                continue
            
            if move not in legal_moves:
                print(f"❌ Position {move} is occupied!")
                print(f"Legal moves: {legal_moves}")
                continue
            
            return move
            
        except ValueError:
            print("❌ Please enter a number (0-8)")


def get_model_move(
    model: torch.nn.Module,
    board: TicTacToeBoard,
    model_player: Player,
    device: str,
    show_analysis: bool = True
) -> int:
    """
    Get move from model with optional analysis display.
    
    CRITICAL: Canonicalizes board before inference!
    """
    # Canonicalize board
    canon_board = canonicalize_for_model(board.state, model_player)
    
    # Convert to tensor
    state = torch.tensor(
        canon_board,
        dtype=torch.long,
        device=device
    ).unsqueeze(0)
    
    # Get model output
    model.eval()
    with torch.no_grad():
        output = model(state)
        
        policy_logits = output['policy_logits'].squeeze(0)
        value = output['value'].item()
        probs = torch.softmax(policy_logits, dim=-1)
    
    # Show analysis
    if show_analysis:
        print(f"\n🤖 AI Analysis:")
        print(f"   Position evaluation: {value:+.3f}")
        print(f"   (Positive = AI advantage)")
        
        # Show top 3 moves
        legal_moves = board.get_legal_moves()
        legal_probs = [(m, probs[m].item()) for m in legal_moves]
        legal_probs.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\n   Top move considerations:")
        for i, (move, prob) in enumerate(legal_probs[:3], 1):
            print(f"      {i}. Position {move}: {prob*100:.1f}%")
    
    # Get move (greedy)
    move = model.get_move(state, temperature=0.0)
    
    return move


def play_game(device: str = "cuda", model_path: Optional[str] = None):
    """Play one complete game"""
    
    # Load model
    print("\n" + "="*70)
    print("   TIC-TAC-TOE: HUMAN vs AI TRANSFORMER")
    print("="*70)
    
    if model_path is None:
        model_path = BEST_MODEL_PATH
    
    print(f"\nLoading model from {model_path}...")
    
    try:
        model = create_model()
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        print("✓ Model loaded successfully!")
    except FileNotFoundError:
        print(f"❌ Model not found at {model_path}")
        print("Please train the model first using: python main.py")
        return
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Choose sides
    print("\n" + "─"*70)
    while True:
        choice = input("Do you want to play as X (first) or O (second)? [X/O]: ").upper()
        if choice in ['X', 'O']:
            break
        print("Please enter X or O")
    
    human_player = Player.X if choice == 'X' else Player.O
    model_player = Player.O if human_player == Player.X else Player.X
    
    print(f"\n✓ You are: {human_player.name}")
    print(f"✓ AI is: {model_player.name}")
    
    if human_player == Player.X:
        print("\n🎮 You go first!")
    else:
        print("\n🤖 AI goes first!")
    
    print_position_guide()
    
    # Play game
    board = TicTacToeBoard()
    move_count = 0
    
    while not board.is_terminal():
        move_count += 1
        
        print(f"\n{'─'*70}")
        print(f"Move {move_count} - {board.current_player.name}'s turn")
        print(f"{'─'*70}")
        
        print_board_beautiful(board)
        
        if board.current_player == human_player:
            # Human's turn
            print(f"\n🎮 YOUR TURN ({human_player.name})")
            print(f"Legal moves: {board.get_legal_moves()}")
            move = get_human_move(board)
            print(f"✓ You played position {move}")
        else:
            # AI's turn
            print(f"\n🤖 AI TURN ({model_player.name})")
            move = get_model_move(model, board, model_player, device)
            print(f"\n✓ AI played position {move}")
        
        board.make_move(move)
    
    # Game over
    print(f"\n{'='*70}")
    print("           GAME OVER")
    print(f"{'='*70}")
    
    print_board_beautiful(board)
    
    result = board.get_result()
    
    if result == GameResult.DRAW:
        print("\n🤝 It's a DRAW!")
        print("   Both played perfectly!")
    elif (result == GameResult.X_WINS and human_player == Player.X) or \
         (result == GameResult.O_WINS and human_player == Player.O):
        print("\n🎉 CONGRATULATIONS! You won!")
        print("   🚨 This shouldn't happen - the AI made a mistake!")
    else:
        print("\n🤖 AI wins!")
        print("   The AI played optimally.")
    
    print("="*70)


def main():
    """Main loop - play multiple games"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")
    
    while True:
        play_game(device)
        
        print("\n")
        again = input("Play again? [y/n]: ").lower()
        if again not in ['y', 'yes']:
            break
    
    print("\n👋 Thanks for playing!\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Game interrupted. Thanks for playing!")