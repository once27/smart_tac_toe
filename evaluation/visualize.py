import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from game.board import TicTacToeBoard

def plot_attention_weights(model, board_state: np.ndarray, layer_idx=0, head_idx=0):
    """
    Visualizes what part of the board the Transformer is 'looking at'.
    """
    model.eval()
    state_tensor = torch.tensor(board_state, dtype=torch.long).unsqueeze(0)
    
    # We need to modify forward() to return attention weights
    output = model(state_tensor, return_attention=True)
    # Shape: (batch, heads, seq, seq)
    attn = output['attention'][layer_idx][0, head_idx].detach().cpu().numpy()
    
    plt.figure(figsize=(8, 6))
    labels = [f"Pos {i}" for i in range(9)]
    sns.heatmap(attn, annot=True, xticklabels=labels, yticklabels=labels, cmap="viridis")
    plt.title(f"Attention Map: Layer {layer_idx}, Head {head_idx}")
    plt.xlabel("Key (What is being looked at)")
    plt.ylabel("Query (Which square is looking)")
    plt.savefig("attention_heatmap.png")
    plt.close()

def plot_policy_probs(logits: torch.Tensor, board_state: np.ndarray):
    """Visualizes the probability the model assigns to each move."""
    probs = torch.softmax(logits, dim=-1).detach().cpu().numpy().reshape(3, 3)
    
    plt.figure(figsize=(5, 5))
    sns.heatmap(probs, annot=True, fmt=".2f", cmap="Blues", cbar=False)
    plt.title("Model Policy (Move Probabilities)")
    plt.savefig("policy_visualization.png")
    plt.close()