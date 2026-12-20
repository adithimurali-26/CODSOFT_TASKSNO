# CODSOFT Internship – Task 3: Tic-Tac-Toe AI

## Project Overview

A desktop Tic-Tac-Toe game built with Python and Tkinter where a human player (**X**) competes against an unbeatable AI agent (**O**). The AI uses the **Minimax algorithm** enhanced with **Alpha-Beta Pruning** to evaluate all possible future game states and always choose the optimal move.

---

## Objective

- Build an interactive 3×3 Tic-Tac-Toe game with a clean graphical user interface.
- Implement the Minimax search algorithm with Alpha-Beta Pruning so the AI never loses against a human player.
- Demonstrate core concepts of game theory, adversarial search, and AI decision-making.

---

## Features

- **Classic 3×3 Board**: Clean, responsive Tkinter interface.
- **Human vs. Unbeatable AI**: You play as `X` (moving first) and the AI plays as `O`.
- **Minimax + Alpha-Beta Pruning**: Optimal move selection with depth-based scoring (prefers faster wins).
- **Game State Detection**: Automatically detects human wins, AI wins, and draws, and highlights the winning line.
- **Move Validation**: Prevents clicking occupied cells, clicking while the AI is thinking, or making moves after the game ends.
- **Live Status Messages**: Displays `Your Turn`, `AI Thinking...`, `You Win!`, `AI Wins!`, and `It's a Draw!`.
- **Scoreboard & Restart**: Tracks session scores (`You (X)`, `Draws`, `AI (O)`) and includes a **Restart Game** button.

---

## Technologies Used

- **Python 3**
- **Tkinter** (Python's standard GUI library)
- **Minimax Algorithm** with **Alpha-Beta Pruning**

---

## Project Structure

```text
Task_3_Tic_Tac_Toe_AI/
├── tic_tac_toe.py      # Main Tkinter GUI application and Minimax AI engine
├── requirements.txt    # Documents standard-library-only dependencies
└── README.md           # Project documentation
```

---

## Python and Tkinter Requirements

- **Python**: Python 3.8 or higher (verified on Python 3.9.6)
- **Tkinter**: Included with standard Python installations (verified on Tk 8.5 on macOS)
- **Third-Party Packages**: None required

Verify your environment with:
```bash
python3 --version
python3 -c "import tkinter; print(tkinter.TkVersion)"
```

---

## How the Minimax Algorithm Works

Tic-Tac-Toe is a **zero-sum, deterministic, two-player game** with perfect information. The Minimax algorithm models the game as a tree of all possible moves:

1. **Maximizing Player (`O` – AI)**: Attempts to maximize the board evaluation score.
2. **Minimizing Player (`X` – Human)**: Assumed to play optimally to minimize the AI's score.
3. **Terminal State Scoring**:
   - **AI Wins (`O`)**: `+10 - depth` (encourages winning in fewer moves)
   - **Human Wins (`X`)**: `depth - 10` (discourages losing, and delays losses if unavoidable)
   - **Draw**: `0`
4. **Alpha-Beta Pruning**: Tracks the best guaranteed scores (`alpha` for the maximizer, `beta` for the minimizer) and prunes branches that cannot affect the final decision, making the search faster without changing the optimal result.

---

## How the AI Selects Its Moves

When it is the AI's turn (`handle_ai_move` -> `get_best_move`):

1. It iterates through every empty cell on the 3×3 board.
2. For each candidate cell, it temporarily places `O` and calls `minimax(board, 0, False)` to simulate the human's optimal response and all subsequent turns.
3. It restores the cell to empty (`""`) after evaluating that branch.
4. It selects the cell with the highest Minimax score and places `O` on the board.

Because the 3×3 game tree is explored completely with optimal play assumed for both sides, the AI can **never lose**—at best, a human playing perfectly can force a draw.

---

## Installation Instructions

1. Ensure **Python 3** (with Tkinter support) is installed on your system:
   ```bash
   python3 --version
   python3 -c "import tkinter; print(tkinter.TkVersion)"
   ```
2. Navigate to the project directory:
   ```bash
   cd Task_3_Tic_Tac_Toe_AI
   ```
3. *(Optional)* No external packages are needed, as documented in `requirements.txt`.

---

## Execution Instructions

Run the application using Python 3:

```bash
python3 tic_tac_toe.py
```

---

## How to Play the Game

1. Launch the application (`python3 tic_tac_toe.py`).
2. You play as **X** and always take the first turn. Click any empty cell on the 3×3 grid.
3. The status banner changes to **`AI Thinking...`** briefly while the AI computes and places **O**.
4. Continue alternating turns until someone gets three in a row (horizontally, vertically, or diagonally) or all 9 cells are filled.
5. View the result in the status banner (**`AI Wins!`** or **`It's a Draw!`**) and click **Restart Game** to play another round.

---

## Sample Gameplay

1. **Start**: Status shows `Your Turn`. You click the center cell `(1, 1)` to place `X`.
2. **AI Response**: Status shows `AI Thinking...`, then the AI places `O` in a corner such as `(0, 0)`.
3. **Mid-Game**: You place `X` at `(0, 2)`, threatening a diagonal/row. The AI immediately blocks at `(2, 0)` or `(1, 2)` depending on optimal evaluation.
4. **End of Round**:
   - If you make a mistake, the AI creates a fork or completes three `O`s in a row, displaying `AI Wins!`.
   - If you play optimally, all 9 cells fill with no winner, displaying `It's a Draw!`.
5. **Restart**: Click **Restart Game** to clear the board and reset the status to `Your Turn` while keeping the session scoreboard.

---

## Troubleshooting

- **`ModuleNotFoundError: No module named 'tkinter'`**:
  - On macOS (Homebrew Python), install Tk support with `brew install python-tk`.
  - On Ubuntu/Debian Linux, install it with `sudo apt-get install python3-tk`.
- **macOS `DEPRECATION WARNING: The system version of Tk is deprecated...`**:
  - This is a harmless system notice from macOS's built-in Python 3.9 / Tk 8.5 and does not affect gameplay. To silence it, run:
    ```bash
    TK_SILENCE_DEPRECATION=1 python3 tic_tac_toe.py
    ```
- **Window does not appear in front**:
  - Check your Dock or application switcher for the `Tic-Tac-Toe AI` window.

---

## CODSOFT Internship Details

- **Organization**: CODSOFT
- **Track**: Artificial Intelligence Internship
- **Task**: Task 3 – Tic-Tac-Toe AI (CodSoft AI Internship Catalog Task 2)
- **Author**: Adithi Murali
