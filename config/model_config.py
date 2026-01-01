"""
Centralized model configuration.
This ensures consistency across training, evaluation, and play.
"""

MODEL_CONFIG = {
    "d_model": 128,
    "n_heads": 4,
    "n_layers": 2,  # Reduced from 3 - tic-tac-toe is simple
    "d_ff": 256,
    "dropout": 0.1,
    "positional_encoding": "learned"  # or "spatial"
}

TRAINING_CONFIG = {
    "batch_size": 512,
    "learning_rate": 1e-3,
    "epochs": 100,
    "grad_clip": 1.0,
    "policy_weight": 1.0,
    "value_weight": 0.5,  # Reduced - policy is more important
    "policy_temperature": 0.3,  # For converting minimax scores to soft targets
    "exploration_rate": 0.1,
}

BEST_MODEL_PATH = "model_best.pt"


def create_model():
    """Factory function to create model with consistent config"""
    from models.transformer import TicTacToeTransformer
    return TicTacToeTransformer(**MODEL_CONFIG)