"""
Central configuration for model architecture.

This ensures all scripts (training, evaluation, play) use the same architecture.
"""

# Model architecture configuration
MODEL_CONFIG = {
    'd_model': 128,      # Embedding dimension
    'n_heads': 4,        # Number of attention heads
    'n_layers': 3,       # Number of transformer blocks
    'd_ff': 256,         # Feed-forward hidden dimension
    'dropout': 0.1,      # Dropout probability
    'positional_encoding': 'learned'  # 'learned' or 'spatial'
}

# Training configuration
TRAINING_CONFIG = {
    'epochs': 100,
    'games_per_epoch': 1000,
    'batch_size': 256,
    'learning_rate': 1e-3,
    'exploration_rate': 0.05,
    'policy_temperature': 0.1,  # CRITICAL: lower = sharper policies
    'train_ratio': 0.95,
    'grad_clip': 1.0
}

# Evaluation configuration
EVAL_CONFIG = {
    'games_per_evaluation': 50,
    'eval_frequency': 10  # Evaluate every N epochs
}

# File paths
MODEL_PATH = "model.pt"
BEST_MODEL_PATH = "model_best.pt"


def create_model():
    """Factory function to create model with correct config"""
    from models.transformer import TicTacToeTransformer
    return TicTacToeTransformer(**MODEL_CONFIG)


def print_config():
    """Print current configuration"""
    print("="*70)
    print("MODEL CONFIGURATION")
    print("="*70)
    for key, value in MODEL_CONFIG.items():
        print(f"  {key:20s}: {value}")
    
    print("\n" + "="*70)
    print("TRAINING CONFIGURATION")
    print("="*70)
    for key, value in TRAINING_CONFIG.items():
        print(f"  {key:20s}: {value}")
    print("="*70)


if __name__ == "__main__":
    print_config()
    print("\nModel parameter count:")
    model = create_model()
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  {num_params:,} parameters")