import numpy as np
from typing import Dict, List
from game.board import GameResult

def calculate_win_rates(results: Dict) -> Dict[str, float]:
    """Calculates percentage-based metrics from Counter results."""
    stats = {}
    for perspective in ["as_X", "as_O"]:
        total = sum(results[perspective].values())
        if total == 0: continue
        
        # In Tic-Tac-Toe, a DRAW against Minimax is a "success"
        stats[f"{perspective}_win_rate"] = results[perspective][GameResult.X_WINS if perspective == "as_X" else GameResult.O_WINS] / total
        stats[f"{perspective}_draw_rate"] = results[perspective][GameResult.DRAW] / total
        stats[f"{perspective}_loss_rate"] = 1.0 - stats[f"{perspective}_win_rate"] - stats[f"{perspective}_draw_rate"]
        
    return stats

def analyze_move_quality(model, games=20):
    """
    Checks how often the model chooses an 'optimal' move 
    according to Minimax scores.
    """
    # This helps you see if the model is 'thinking' correctly 
    # even if it eventually loses.
    pass