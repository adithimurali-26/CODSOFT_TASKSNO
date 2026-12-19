"""
CODSOFT Internship - Task 3: Tic-Tac-Toe AI
A classic 3x3 Tic-Tac-Toe game with a Tkinter GUI where a human player (X)
plays against an unbeatable AI agent (O) powered by the Minimax algorithm
with Alpha-Beta Pruning.
"""

import math
import tkinter as tk

# Constants representing players and empty cells
HUMAN = "X"
AI = "O"
EMPTY = ""

# All 8 possible winning combinations (rows, columns, diagonals)
WINNING_COMBINATIONS = (
    (0, 1, 2),  # Top row
    (3, 4, 5),  # Middle row
    (6, 7, 8),  # Bottom row
    (0, 3, 6),  # Left column
    (1, 4, 7),  # Middle column
    (2, 5, 8),  # Right column
    (0, 4, 8),  # Main diagonal
    (2, 4, 6),  # Anti-diagonal
)


def get_winning_line(board):
    """Return (winner, combo) if a player has won, otherwise (None, None)."""
    for combo in WINNING_COMBINATIONS:
        a, b, c = combo
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a], combo
    return None, None


def check_winner(board):
    """Return the winning player ('X' or 'O'), or None if there is no winner."""
    winner, _ = get_winning_line(board)
    return winner


def is_board_full(board):
    """Return True if all cells on the board are occupied."""
    return EMPTY not in board


def get_available_moves(board):
    """Return a list of indices for all empty cells on the board."""
    return [index for index, cell in enumerate(board) if cell == EMPTY]


def minimax(board, depth, is_maximizing, alpha=-math.inf, beta=math.inf):
    """
    Evaluate the board state recursively using Minimax with Alpha-Beta Pruning.

    - AI ('O') is the maximizing player trying to get the highest score.
    - Human ('X') is the minimizing player trying to get the lowest score.
    - Depth is used so the AI prefers faster wins and slower losses.
    """
    winner = check_winner(board)
    if winner == AI:
        return 10 - depth
    if winner == HUMAN:
        return depth - 10
    if is_board_full(board):
        return 0

    if is_maximizing:
        best_score = -math.inf
        for move in get_available_moves(board):
            board[move] = AI
            score = minimax(board, depth + 1, False, alpha, beta)
            board[move] = EMPTY
            best_score = max(best_score, score)
            alpha = max(alpha, best_score)
            if beta <= alpha:
                break  # Prune remaining branches
        return best_score
    else:
        best_score = math.inf
        for move in get_available_moves(board):
            board[move] = HUMAN
            score = minimax(board, depth + 1, True, alpha, beta)
            board[move] = EMPTY
            best_score = min(best_score, score)
            beta = min(beta, best_score)
            if beta <= alpha:
                break  # Prune remaining branches
        return best_score


def get_best_move(board):
    """Determine and return the optimal cell index (0-8) for the AI player."""
    available_moves = get_available_moves(board)
    if not available_moves:
        return None

    best_score = -math.inf
    best_move = available_moves[0]

    for move in available_moves:
        board[move] = AI
        score = minimax(board, 0, False)
        board[move] = EMPTY
        if score > best_score:
            best_score = score
            best_move = move

    return best_move


class TicTacToeApp:
    """Tkinter GUI application for the Tic-Tac-Toe AI game."""

    def __init__(self, root):
        self.root = root
        self.root.title("Tic-Tac-Toe AI")
        self.root.resizable(False, False)
        self.root.configure(bg="#F8FAFC")

        # Game state
        self.board = [EMPTY] * 9
        self.game_over = False
        self.is_ai_turn = False
        self.scores = {HUMAN: 0, AI: 0, "Draws": 0}
        self.pending_ai_job = None

        self._build_ui()

    def _build_ui(self):
        """Create and arrange all GUI widgets."""
        container = tk.Frame(self.root, bg="#F8FAFC", padx=24, pady=20)
        container.pack()

        # Title
        title_label = tk.Label(
            container,
            text="Tic-Tac-Toe AI",
            font=("Helvetica", 22, "bold"),
            bg="#F8FAFC",
            fg="#0F172A",
        )
        title_label.pack(pady=(0, 4))

        subtitle_label = tk.Label(
            container,
            text="You (X) vs Unbeatable AI (O)",
            font=("Helvetica", 12),
            bg="#F8FAFC",
            fg="#64748B",
        )
        subtitle_label.pack(pady=(0, 12))

        # Status banner
        self.status_label = tk.Label(
            container,
            text="Your Turn",
            font=("Helvetica", 15, "bold"),
            bg="#E2E8F0",
            fg="#1E293B",
            width=22,
            pady=8,
        )
        self.status_label.pack(pady=(0, 16))

        # 3x3 Game Board
        board_frame = tk.Frame(container, bg="#CBD5E1", padx=4, pady=4)
        board_frame.pack()

        self.buttons = []
        for index in range(9):
            row, col = divmod(index, 3)
            btn = tk.Button(
                board_frame,
                text="",
                font=("Helvetica", 32, "bold"),
                width=4,
                height=2,
                bg="#FFFFFF",
                fg="#0F172A",
                activebackground="#F1F5F9",
                relief="flat",
                bd=0,
                highlightthickness=0,
                cursor="hand2",
                command=lambda idx=index: self.handle_human_move(idx),
            )
            btn.grid(row=row, column=col, padx=3, pady=3)
            self.buttons.append(btn)

        # Scoreboard
        self.score_label = tk.Label(
            container,
            text=self._format_scores(),
            font=("Helvetica", 12),
            bg="#F8FAFC",
            fg="#475569",
        )
        self.score_label.pack(pady=(14, 12))

        # Restart Button
        restart_btn = tk.Button(
            container,
            text="Restart Game",
            font=("Helvetica", 13, "bold"),
            bg="#2563EB",
            fg="#0F172A",
            activebackground="#DBEAFE",
            padx=18,
            pady=8,
            relief="raised",
            cursor="hand2",
            command=self.restart_game,
        )
        restart_btn.pack()

    def _format_scores(self):
        """Return a formatted scoreboard string."""
        return (
            f"You (X): {self.scores[HUMAN]}   |   "
            f"Draws: {self.scores['Draws']}   |   "
            f"AI (O): {self.scores[AI]}"
        )

    def _update_status(self, message, bg="#E2E8F0", fg="#1E293B"):
        """Update the status label text and colors."""
        self.status_label.config(text=message, bg=bg, fg=fg)

    def handle_human_move(self, index):
        """Process a click on cell `index` by the human player."""
        # Ignore clicks if the game has ended, AI is thinking, or cell is occupied
        if self.game_over or self.is_ai_turn or self.board[index] != EMPTY:
            return

        self._place_mark(index, HUMAN)

        if self._check_game_end():
            return

        # Lock board and schedule AI move so the UI updates smoothly
        self.is_ai_turn = True
        self._update_status("AI Thinking...", bg="#FEF3C7", fg="#92400E")
        self.pending_ai_job = self.root.after(250, self.handle_ai_move)

    def handle_ai_move(self):
        """Compute and execute the AI's optimal move."""
        self.pending_ai_job = None
        if self.game_over:
            return

        best_move = get_best_move(self.board)
        if best_move is not None:
            self._place_mark(best_move, AI)

        self.is_ai_turn = False
        if not self._check_game_end():
            self._update_status("Your Turn", bg="#E2E8F0", fg="#1E293B")

    def _place_mark(self, index, player):
        """Update board state and button appearance for a move."""
        self.board[index] = player
        color = "#2563EB" if player == HUMAN else "#DC2626"
        self.buttons[index].config(
            text=player,
            fg=color,
            disabledforeground=color,
            cursor="arrow",
        )

    def _check_game_end(self):
        """Check for win or draw, update UI/scores, and return True if game ended."""
        winner, winning_combo = get_winning_line(self.board)
        if winner is not None:
            self.game_over = True
            self.scores[winner] += 1
            self.score_label.config(text=self._format_scores())

            # Highlight winning cells
            for idx in winning_combo:
                self.buttons[idx].config(bg="#DCFCE7", highlightbackground="#22C55E")

            if winner == HUMAN:
                self._update_status("You Win!", bg="#DCFCE7", fg="#166534")
            else:
                self._update_status("AI Wins!", bg="#FEE2E2", fg="#991B1B")

            self._disable_all_buttons()
            return True

        if is_board_full(self.board):
            self.game_over = True
            self.scores["Draws"] += 1
            self.score_label.config(text=self._format_scores())
            self._update_status("It's a Draw!", bg="#E0E7FF", fg="#3730A3")
            self._disable_all_buttons()
            return True

        return False

    def _disable_all_buttons(self):
        """Disable all board buttons after the game finishes."""
        for btn in self.buttons:
            btn.config(cursor="arrow")

    def restart_game(self):
        """Reset the board and start a new round."""
        if self.pending_ai_job is not None:
            self.root.after_cancel(self.pending_ai_job)
            self.pending_ai_job = None

        self.board = [EMPTY] * 9
        self.game_over = False
        self.is_ai_turn = False

        for btn in self.buttons:
            btn.config(
                text="",
                bg="#FFFFFF",
                fg="#0F172A",
                highlightbackground="#FFFFFF",
                cursor="hand2",
            )

        self._update_status("Your Turn", bg="#E2E8F0", fg="#1E293B")


def main():
    """Launch the Tic-Tac-Toe AI Tkinter application."""
    root = tk.Tk()
    TicTacToeApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
