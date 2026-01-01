import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from models.transformer import TicTacToeTransformer
from game.board import TicTacToeBoard, Player
from config.model_config import create_model, BEST_MODEL_PATH


def visualize_attention(board_state, layer=0, head=0):
    """
    Visualize attention for a single board state.
    """

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model
    model = create_model()
    checkpoint = torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Prepare input
    state = torch.tensor(board_state, dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        out = model(state, return_attention=True)

    # attention[layer] shape: (batch, heads, 9, 9)
    attn = out["attention"][layer][0, head].cpu().numpy()

    # Plot
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        attn,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        square=True,
        xticklabels=range(9),
        yticklabels=range(9)
    )

    plt.title(f"Attention Map — Layer {layer}, Head {head}")
    plt.xlabel("Key Position")
    plt.ylabel("Query Position")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Example board (canonical: model is X)
    # X | O | .
    # . | X | .
    # O | . | .
    board = np.array([
        1, 2, 0,
        0, 1, 0,
        2, 0, 0
    ], dtype=np.int64)

    visualize_attention(board)
