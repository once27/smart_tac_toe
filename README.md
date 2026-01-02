# 🧠 Smart Tac Toe — Transformer from Scratch (MFRP-style)

A **from-scratch Transformer-based Tic Tac Toe agent**, inspired by **AlphaZero-style principles**, with a strong theoretical foundation and a clean, testable architecture.

This project demonstrates how **self-attention**, **canonical board representations**, and **policy–value learning** can be applied to a perfect-information game without relying on external game engines or pre-built Transformer modules.

---

## ✨ Key Highlights

- Transformer **implemented from scratch** 
- **Canonicalized board representation** (player-relative learning)
- Single **policy–value network**
- Supervised training using **optimal Minimax**
- Robust **evaluation vs perfect Minimax**
- Attention **visualization utilities**
- Interactive **terminal play mode**
- Config-driven, test-covered architecture

---

## 📌 Core Idea (Very Important)

> The model always sees itself as **Player X** internally.

This is achieved using **canonicalization**, allowing **one single network** to play optimally as both **X and O**.

This design directly follows the assumptions used in **AlphaZero-style learning**.

---

## 🧩 Architecture Overview

### Input Representation

- Board is encoded as a sequence of **9 tokens**
- Encoding scheme:
  - `0` → empty
  - `1` → current player (self)
  - `2` → opponent

Canonicalization ensures:
- The model always learns from the **current player’s perspective**
- Symmetry between X and O is preserved
- One model can play both sides

---

### Transformer Model

| Component | Value |
|---------|------|
Number of layers | **2**
Activation | **ReLU**
Attention | Multi-head self-attention
Positional Encoding | Applied to board tokens
Heads | Policy + Value

---

### Output Heads

#### 🧠 Policy Head
- Predicts probability distribution over 9 board positions
- Weight in loss: **1.0**

#### 🔢 Value Head
- Predicts game outcome:
  - `+1` → win
  - `0` → draw
  - `-1` → loss
- Weight in loss: **0.5**

---

## 📉 Loss Function

```
Total Loss = Policy Loss + 0.5 × Value Loss
```

- **Policy Loss**: cross-entropy with illegal-move masking
- **Value Loss**: mean squared error (MSE)

Terminal states:
- Train **only value head**
- Policy loss is skipped (correct game-theoretic behavior)

---

## 🎓 Training Strategy

- Training data generated using **perfect Minimax**
- Boards are **canonicalized before training**
- Supervised learning (no self-play yet)
- Illegal moves are masked
- NaN-safe loss computation
- Gradient clipping applied

Canonicalized training data is optionally cached under the `data/` directory.

---

## 🧪 Evaluation

Evaluation is done against **perfect Minimax**, not just loss metrics.

### Evaluation Modes

1. **Automated Evaluation**
   - Model vs Minimax
   - Tracks win / draw / loss
   - Uses canonicalized board representation

2. **Attention Visualization**
   - Inspect attention maps
   - Understand what the model focuses on
   - Implemented in `evaluation/visualize.py`

3. **Human Play**
   - Terminal-based play
   - Model loads the **best verified checkpoint**
   - Model should never lose (draw-only)

---

## ▶️ How to Run

### 1️⃣ Train the Model

```bash
python main.py
```

This will:
- Train the transformer
- Save latest model (`model.pt`)
- Evaluate vs Minimax
- Save best model as `model_best.pt` (if optimal)

---

### 2️⃣ Evaluate vs Minimax

```bash
python evaluation/evaluate_vs_minimax.py
```

---

### 3️⃣ Visualize Attention

```bash
python evaluation/visualize.py
```

---

### 4️⃣ Play Against the Model

```bash
python play.py
```

The game runs in the terminal.  
The model loads **`model_best.pt`** and uses canonicalized inference.

---

## 📁 Project Structure

```
smart_tac_toe/
├── main.py
├── play.py
│
├── models/
│   ├── transformer.py
│   ├── attention.py
│
├── training/
│   ├── trainer.py
│   ├── data_generation.py
│
├── evaluation/
│   ├── evaluate_vs_minimax.py
│   ├── visualize.py
│
├── game/
│   ├── board.py
│   ├── minimax.py
│
├── config/
│   ├── model_config.py
│
├── data/
│   └── canonicalized_games/
│
├── tests/
│
└── README.md
```

---

## 🧠 Why Canonicalization Matters

Without canonicalization:
- The model must learn **two separate games**
- Sample efficiency drops
- Generalization suffers

With canonicalization:
- One network plays both sides
- Matches MFRP assumptions
- Cleaner theory and practice

Canonicalization is used consistently in:
- Training
- Evaluation
- Visualization
- Human play

---

## ⚠️ Important Note on Inference

The model outputs a **policy distribution**, not hard rules.

- Greedy `argmax` can make tactical mistakes
- This is expected without MCTS
- The policy is a *prior*, not a solver

This behavior matches **policy–value networks without search**.

---

## 🚀 Future Work

- Add **MCTS** for perfect play
- Introduce **self-play training**
- Extend to larger board games
- Add GUI interface

---





