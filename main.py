"""
Main training script - FIXED VERSION

Usage:
    python main.py                    # Train from scratch
    python main.py --resume          # Resume from checkpoint
    python main.py --epochs 50       # Custom number of epochs
"""

import os
import argparse
import torch
from pathlib import Path

from config.model_config import create_model, TRAINING_CONFIG, BEST_MODEL_PATH
from training.data_generation import (
    GameDataGenerator,
    save_samples,
    load_samples,
    create_dataloaders
)
from training.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description='Train Tic-Tac-Toe Transformer')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--games', type=int, default=50000, help='Training games to generate')
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')
    parser.add_argument('--eval-only', action='store_true', help='Only evaluate existing model')
    args = parser.parse_args()

    # Setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*70}")
    print("TIC-TAC-TOE TRANSFORMER TRAINING")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*70}\n")

    # Create directories
    Path("checkpoints").mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)

    # ============================================================
    # STEP 1: GENERATE OR LOAD DATA
    # ============================================================
    
    data_path = "data/training_data.npz"
    
    if not os.path.exists(data_path):
        print("="*70)
        print("STEP 1: GENERATING TRAINING DATA")
        print("="*70)
        print(f"Generating {args.games} optimal games...")
        print(f"Exploration rate: {TRAINING_CONFIG['exploration_rate']}")
        print()
        
        generator = GameDataGenerator(seed=42)
        samples = generator.generate_optimal_games(
            num_games=args.games,
            exploration_rate=TRAINING_CONFIG['exploration_rate']
        )
        
        save_samples(samples, data_path)
        print(f"\n✓ Generated {len(samples)} samples")
        print(f"✓ Average samples per game: {len(samples)/args.games:.1f}")
    else:
        print("="*70)
        print("STEP 1: LOADING EXISTING DATA")
        print("="*70)
        samples = load_samples(data_path)
    
    print()

    # ============================================================
    # STEP 2: CREATE DATALOADERS
    # ============================================================
    
    print("="*70)
    print("STEP 2: CREATING DATALOADERS")
    print("="*70)
    
    train_loader, val_loader = create_dataloaders(
        samples,
        batch_size=TRAINING_CONFIG['batch_size'],
        train_ratio=0.95
    )
    
    print(f"✓ Training batches: {len(train_loader)}")
    print(f"✓ Validation batches: {len(val_loader)}")
    print(f"✓ Batch size: {TRAINING_CONFIG['batch_size']}")
    print()

    # ============================================================
    # STEP 3: CREATE MODEL
    # ============================================================
    
    print("="*70)
    print("STEP 3: INITIALIZING MODEL")
    print("="*70)
    
    model = create_model()
    model.to(device)
    
    num_params = model.count_parameters()
    print(f"✓ Model created")
    print(f"✓ Parameters: {num_params:,}")
    print(f"✓ Architecture:")
    print(f"    - Embedding dim: {model.d_model}")
    print(f"    - Transformer layers: {len(model.blocks)}")
    print(f"    - Attention heads: {model.blocks[0].attention.n_heads}")
    print()

    # ============================================================
    # STEP 4: CREATE TRAINER
    # ============================================================
    
    print("="*70)
    print("STEP 4: INITIALIZING TRAINER")
    print("="*70)
    
    trainer = Trainer(
        model,
        device=device,
        lr=TRAINING_CONFIG['learning_rate'],
        grad_clip=TRAINING_CONFIG['grad_clip'],
        policy_weight=TRAINING_CONFIG['policy_weight'],
        value_weight=TRAINING_CONFIG['value_weight']
    )
    
    # Resume from checkpoint if requested
    if args.resume and os.path.exists("checkpoints/latest.pt"):
        print("Resuming from checkpoint...")
        trainer.load_checkpoint("checkpoints/latest.pt")
    
    print(f"✓ Trainer initialized")
    print(f"✓ Learning rate: {TRAINING_CONFIG['learning_rate']}")
    print(f"✓ Policy weight: {TRAINING_CONFIG['policy_weight']}")
    print(f"✓ Value weight: {TRAINING_CONFIG['value_weight']}")
    print()

    # ============================================================
    # STEP 5: EVAL ONLY MODE
    # ============================================================
    
    if args.eval_only:
        print("="*70)
        print("EVALUATION MODE")
        print("="*70)
        
        if os.path.exists(BEST_MODEL_PATH):
            checkpoint = torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True)
            trainer.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Loaded model from {BEST_MODEL_PATH}")
        
        trainer.evaluate_vs_minimax(num_games=100)
        return

    # ============================================================
    # STEP 6: TRAINING LOOP
    # ============================================================
    
    print("="*70)
    print("STEP 5: TRAINING")
    print("="*70)
    print(f"Total epochs: {args.epochs}")
    print(f"Evaluation frequency: every 10 epochs")
    print()

    best_loss_rate = 1.0
    consecutive_perfect_evals = 0  # Track consecutive perfect evaluations

    for epoch in range(trainer.epoch + 1, args.epochs + 1):
        # Train
        train_metrics = trainer.train_epoch(train_loader)
        
        # Evaluate every 10 epochs
        if epoch % 10 == 0:
            # Use larger sample for more robust evaluation
            results = trainer.evaluate_vs_minimax(num_games=100)
            
            total_losses = results['X_losses'] + results['O_losses']
            loss_rate = total_losses / 200
            
            # Save if improved
            if loss_rate < best_loss_rate:
                best_loss_rate = loss_rate
                trainer.best_loss_rate = best_loss_rate
                trainer.save_checkpoint(BEST_MODEL_PATH, is_best=True)
            
            # Track consecutive perfect evaluations
            if loss_rate == 0.0:
                consecutive_perfect_evals += 1
                print(f"\n✓ Perfect evaluation #{consecutive_perfect_evals}")
                
                # DISABLED: Early stopping - let it train full epochs for better generalization
                # The model can pass evaluation but still have edge case bugs
                # if consecutive_perfect_evals >= 3:
                #     print("\n" + "="*70)
                #     print("🎉 CONSISTENT PERFECT PLAY ACHIEVED!")
                #     print("="*70)
                #     print("Model has 3 consecutive perfect evaluations (600 games).")
                #     print("Training complete!")
                #     break
            else:
                consecutive_perfect_evals = 0  # Reset counter
        
        # Save regular checkpoint
        if epoch % 10 == 0:
            trainer.save_checkpoint("checkpoints/latest.pt")
    
    # ============================================================
    # FINAL EVALUATION
    # ============================================================
    
    print("\n" + "="*70)
    print("FINAL EVALUATION")
    print("="*70)
    
    # Load best model
    if os.path.exists(BEST_MODEL_PATH):
        checkpoint = torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True)
        trainer.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Loaded best model")
    
    # Comprehensive evaluation
    final_results = trainer.evaluate_vs_minimax(num_games=200)
    
    total_losses = final_results['X_losses'] + final_results['O_losses']
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    print(f"Best loss rate: {best_loss_rate:.1%}")
    print(f"Final evaluation: {total_losses}/400 losses")
    
    if total_losses == 0:
        print("\n🏆 SUCCESS: Model plays perfectly!")
        print("   - Never loses to optimal opponent")
        print("   - Ready for deployment")
    else:
        print("\n⚠️  Model still has weaknesses")
        print("   - Consider training longer")
        print("   - Or increasing model capacity")
    
    print("="*70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        print("Checkpoint saved in checkpoints/latest.pt")
    except Exception as e:
        print(f"\n\n❌ Error during training:")
        print(f"{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()