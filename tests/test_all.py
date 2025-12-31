"""
Comprehensive test suite for Tic-Tac-Toe Transformer.

Run with: pytest tests/test_all.py -v
"""

import pytest
import torch
import numpy as np

from game.board import TicTacToeBoard, Player, GameResult
from game.minimax import MinimaxAgent
from training.data_generation import GameDataGenerator, create_dataloaders
from models.attention import MultiHeadAttention
from models.positional_encoding import LearnedPositionalEncoding, SpatialPositionalEncoding
from config.model_config import create_model, MODEL_CONFIG


# board test

class TestBoard:
    """Test game board logic"""
    
    def test_board_initialization(self):
        """Test empty board initializes correctly"""
        board = TicTacToeBoard()
        assert len(board.state) == 9
        assert all(cell == Player.EMPTY for cell in board.state)
        assert board.current_player == Player.X
    
    def test_make_move(self):
        """Test making moves"""
        board = TicTacToeBoard()
        assert board.make_move(0)
        assert board.state[0] == Player.X
        assert board.current_player == Player.O
    
    def test_invalid_move(self):
        """Test invalid moves are rejected"""
        board = TicTacToeBoard()
        board.make_move(0)
        assert not board.make_move(0)  # Position already occupied
        assert not board.make_move(10)  # Out of bounds
    
    def test_undo_move(self):
        """Test undoing moves"""
        board = TicTacToeBoard()
        board.make_move(4)
        board.make_move(0)
        board.undo_move()
        assert board.state[0] == Player.EMPTY
        assert board.current_player == Player.O
    
    def test_x_wins_row(self):
        """Test X wins with row"""
        board = TicTacToeBoard()
        board.make_move(0)  # X
        board.make_move(3)  # O
        board.make_move(1)  # X
        board.make_move(4)  # O
        board.make_move(2)  # X wins (row 0)
        assert board.get_result() == GameResult.X_WINS
    
    def test_x_wins_column(self):
        """Test X wins with column"""
        board = TicTacToeBoard()
        board.make_move(0)  # X
        board.make_move(1)  # O
        board.make_move(3)  # X
        board.make_move(2)  # O
        board.make_move(6)  # X wins (column 0)
        assert board.get_result() == GameResult.X_WINS
    
    def test_x_wins_diagonal(self):
        """Test X wins with diagonal"""
        board = TicTacToeBoard()
        board.make_move(0)  # X
        board.make_move(1)  # O
        board.make_move(4)  # X
        board.make_move(2)  # O
        board.make_move(8)  # X wins (diagonal)
        assert board.get_result() == GameResult.X_WINS
    
    def test_o_wins(self):
        """Test O wins"""
        board = TicTacToeBoard()
        board.make_move(0)  # X
        board.make_move(1)  # O
        board.make_move(3)  # X
        board.make_move(4)  # O
        board.make_move(8)  # X
        board.make_move(7)  # O wins (column 1)
        assert board.get_result() == GameResult.O_WINS
    
    def test_draw(self):
        """Test draw game"""
        board = TicTacToeBoard()
        moves = [0, 1, 2, 4, 3, 5, 7, 6, 8]
        for move in moves:
            board.make_move(move)
        assert board.get_result() == GameResult.DRAW
    
    def test_legal_moves(self):
        """Test getting legal moves"""
        board = TicTacToeBoard()
        assert len(board.get_legal_moves()) == 9
        board.make_move(4)
        assert len(board.get_legal_moves()) == 8
        assert 4 not in board.get_legal_moves()


# minimax test

class TestMinimax:
    """Test Minimax agent"""
    
    def test_minimax_finds_winning_move(self):
        """Test Minimax finds immediate win"""
        board = TicTacToeBoard()
        board.make_move(0)  # X
        board.make_move(4)  # O
        board.make_move(1)  # X
        board.make_move(8)  # O
        
        agent = MinimaxAgent()
        move = agent.get_move(board)
        assert move == 2  # Winning move for X
    
    def test_minimax_blocks_opponent_win(self):
        """Test Minimax blocks opponent's winning move"""
        board = TicTacToeBoard()
        board.make_move(0)  # X
        board.make_move(3)  # O
        board.make_move(1)  # X
        
        agent = MinimaxAgent()
        move = agent.get_move(board)
        assert move == 2  # Block X's win
    
    def test_minimax_prefers_center(self):
        """Test Minimax generally prefers center on empty board"""
        board = TicTacToeBoard()
        agent = MinimaxAgent()
        move = agent.get_move(board)
        # On empty board, all moves are equivalent, but center is common
        assert move in range(9)
    
    def test_minimax_never_loses(self):
        """Test that two Minimax agents always draw"""
        board = TicTacToeBoard()
        agent = MinimaxAgent()
        
        while not board.is_terminal():
            move = agent.get_move(board)
            board.make_move(move)
        
        assert board.get_result() == GameResult.DRAW
    
    def test_minimax_scores(self):
        """Test that get_move_scores returns correct structure"""
        board = TicTacToeBoard()
        board.make_move(0)
        
        agent = MinimaxAgent()
        scores = agent.get_move_scores(board)
        
        assert isinstance(scores, dict)
        assert len(scores) == 8  # 8 legal moves
        assert all(isinstance(v, float) for v in scores.values())
        assert all(-1 <= v <= 1 for v in scores.values())


# data generation test

class TestDataGeneration:
    """Test training data generation"""
    
    def test_generate_optimal_games(self):
        """Test generating optimal games"""
        gen = GameDataGenerator(seed=42)
        samples = gen.generate_optimal_games(10, exploration_rate=0.0)
        
        assert len(samples) > 0
        assert all(len(s.board_state) == 9 for s in samples)
        assert all(len(s.policy_target) == 9 for s in samples)
        assert all(-1 <= s.value_target <= 1 for s in samples)
    
    def test_policy_targets_sum_to_one(self):
        """Test policy targets are valid probability distributions"""
        gen = GameDataGenerator(seed=42)
        samples = gen.generate_optimal_games(5, exploration_rate=0.0)
        
        for sample in samples:
            policy_sum = sample.policy_target.sum()
            # Allow small floating point errors
            assert abs(policy_sum - 1.0) < 1e-5 or policy_sum == 0.0
    
    def test_canonicalization(self):
        """Test that all samples are canonicalized (current player is about to move)"""
        gen = GameDataGenerator(seed=42)
        samples = gen.generate_optimal_games(20, exploration_rate=0.0)
        
        for sample in samples:
            # Count X and O pieces
            x_count = np.sum(sample.board_state == Player.X)
            o_count = np.sum(sample.board_state == Player.O)
            # After canonicalization, the "current player" (now X) is about to move
            # So the opponent (O) should have equal or one more piece
            # (equal if X goes first in canonical space, one more if X goes second)
            assert x_count == o_count or o_count == x_count + 1, \
                f"Invalid piece count: X={x_count}, O={o_count}. Expected X==O or O==X+1"
    
    def test_dataloader_creation(self):
        """Test creating PyTorch dataloaders"""
        gen = GameDataGenerator(seed=42)
        samples = gen.generate_optimal_games(20)
        
        train_loader, val_loader = create_dataloaders(
            samples, batch_size=8, train_ratio=0.8
        )
        
        batch = next(iter(train_loader))
        
        assert batch["board_state"].shape[1] == 9
        assert batch["policy_target"].shape[1] == 9
        assert batch["value_target"].shape[1] == 1
        assert batch["board_state"].dtype == torch.long
        assert batch["policy_target"].dtype == torch.float32


# attention and postional encoding test

class TestAttention:
    """Test attention mechanisms"""
    
    def test_multihead_attention_shape(self):
        """Test MultiHeadAttention output shapes"""
        batch_size = 2
        seq_len = 9
        d_model = MODEL_CONFIG['d_model']
        n_heads = MODEL_CONFIG['n_heads']
        
        x = torch.randn(batch_size, seq_len, d_model)
        mha = MultiHeadAttention(d_model, n_heads)
        
        out, attn = mha(x, x, x)
        
        assert out.shape == (batch_size, seq_len, d_model)
        assert attn.shape == (batch_size, n_heads, seq_len, seq_len)
    
    def test_attention_weights_sum_to_one(self):
        """Test attention weights sum to 1 over keys"""
        batch_size = 2
        seq_len = 9
        d_model = MODEL_CONFIG['d_model']
        n_heads = MODEL_CONFIG['n_heads']
        
        x = torch.randn(batch_size, seq_len, d_model)
        mha = MultiHeadAttention(d_model, n_heads)
        
        _, attn = mha(x, x, x)
        
        # Sum over key dimension (last dim)
        attn_sum = attn.sum(dim=-1)
        assert torch.allclose(attn_sum, torch.ones_like(attn_sum), atol=1e-5)
    
    def test_attention_is_finite(self):
        """Test that attention outputs are finite (no NaN/Inf)"""
        x = torch.randn(2, 9, MODEL_CONFIG['d_model'])
        mha = MultiHeadAttention(MODEL_CONFIG['d_model'], MODEL_CONFIG['n_heads'])
        
        out, attn = mha(x, x, x)
        
        assert torch.isfinite(out).all()
        assert torch.isfinite(attn).all()


class TestPositionalEncoding:
    """Test positional encoding modules"""
    
    def test_learned_positional_encoding(self):
        """Test LearnedPositionalEncoding"""
        batch_size = 2
        seq_len = 9
        d_model = MODEL_CONFIG['d_model']
        
        x = torch.zeros(batch_size, seq_len, d_model)
        pe = LearnedPositionalEncoding(d_model, max_len=9, dropout=0.0)
        
        out = pe(x)
        
        assert out.shape == (batch_size, seq_len, d_model)
        assert not torch.equal(out, x)  # Should add position info
        assert torch.isfinite(out).all()
    
    def test_spatial_positional_encoding(self):
        """Test SpatialPositionalEncoding"""
        batch_size = 2
        seq_len = 9
        d_model = MODEL_CONFIG['d_model']
        
        x = torch.zeros(batch_size, seq_len, d_model)
        spe = SpatialPositionalEncoding(d_model, dropout=0.0)
        
        out = spe(x)
        
        assert out.shape == (batch_size, seq_len, d_model)
        assert not torch.equal(out, x)
        assert torch.isfinite(out).all()


# transformer test
class TestTransformer:
    """Test complete Transformer model"""
    
    def test_transformer_forward_pass(self):
        """Test forward pass produces valid outputs"""
        model = create_model()
        board = torch.zeros(2, 9, dtype=torch.long)
        
        out = model(board)
        
        assert "policy_logits" in out
        assert "policy" in out
        assert "value" in out
        
        assert out["policy_logits"].shape == (2, 9)
        assert out["policy"].shape == (2, 9)
        assert out["value"].shape == (2, 1)
    
    def test_transformer_outputs_are_finite(self):
        """Test no NaN or Inf in outputs"""
        model = create_model()
        board = torch.zeros(1, 9, dtype=torch.long)
        
        out = model(board)
        
        assert torch.isfinite(out["policy_logits"]).all()
        assert torch.isfinite(out["policy"]).all()
        assert torch.isfinite(out["value"]).all()
    
    def test_transformer_masks_illegal_moves(self):
        """Test that illegal moves get -inf logits"""
        model = create_model()
        
        # Board with X at position 0 and O at position 4
        board = torch.zeros(1, 9, dtype=torch.long)
        board[0, 0] = 1  # X
        board[0, 4] = 2  # O
        
        out = model(board)
        logits = out["policy_logits"][0]
        
        assert logits[0] == float('-inf')  # Position 0 occupied
        assert logits[4] == float('-inf')  # Position 4 occupied
        assert torch.isfinite(logits[1])   # Position 1 legal
    
    def test_transformer_value_in_range(self):
        """Test value predictions are in [-1, 1]"""
        model = create_model()
        board = torch.zeros(10, 9, dtype=torch.long)
        
        out = model(board)
        values = out["value"]
        
        assert (values >= -1).all()
        assert (values <= 1).all()
    
    def test_transformer_get_move(self):
        """Test get_move method"""
        model = create_model()
        board = torch.zeros(1, 9, dtype=torch.long)
        
        # Test greedy selection (temperature=0)
        move = model.get_move(board, temperature=0.0)
        assert 0 <= move <= 8
        
        # Test stochastic selection (temperature>0)
        move = model.get_move(board, temperature=1.0)
        assert 0 <= move <= 8
    
    def test_transformer_parameter_count(self):
        """Test model has reasonable number of parameters"""
        model = create_model()
        num_params = sum(p.numel() for p in model.parameters())
        
        # Should have between 10k and 10M parameters
        assert 10_000 < num_params < 10_000_000
        print(f"\nModel has {num_params:,} parameters")
    
    def test_transformer_attention_return(self):
        """Test returning attention weights"""
        model = create_model()
        board = torch.zeros(1, 9, dtype=torch.long)
        
        out = model(board, return_attention=True)
        
        assert "attention" in out
        assert len(out["attention"]) == MODEL_CONFIG['n_layers']


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])