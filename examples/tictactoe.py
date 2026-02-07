"""Tic-tac-toe — human (O) vs AI (X).

Demonstrates ``iterative_deepening`` with a heuristic evaluation
function, move ordering, and a transposition-table key.  The search
is deep enough to play perfectly (9 plies max), so every game ends
in a draw against optimal play.

Usage::

    python examples/tictactoe.py
"""

from dataclasses import dataclass
from typing import Iterable, Hashable, Tuple, List, Optional
from treesearch import iterative_deepening, negamax_alpha_beta

# ---------- Game model ----------

@dataclass(frozen=True)
class TTT:
    # 0 = empty, +1 = X, -1 = O
    board: Tuple[int, ...]  # length 9

    def side_to_char(self, s: int) -> str:
        return "XO."[s == 1] if s in (1, -1) else "."

    def pretty(self) -> str:
        sym = { 1: "X", -1: "O", 0: " " }
        b = self.board
        rows = [" | ".join(sym[b[i+j]] for j in range(3)) for i in (0,3,6)]
        return "\n---------\n".join(rows)

WINLINES: List[Tuple[int, int, int]] = [
    (0,1,2),(3,4,5),(6,7,8),  # rows
    (0,3,6),(1,4,7),(2,5,8),  # cols
    (0,4,8),(2,4,6),          # diags
]

def _winner(board: Tuple[int, ...]) -> int:
    """Return +1 if X wins, -1 if O wins, 0 otherwise."""
    for a,b,c in WINLINES:
        s = board[a] + board[b] + board[c]
        if s == 3:  return +1
        if s == -3: return -1
    return 0

# ---------- Adapters required by the framework ----------

def legal_moves_ttt(s: TTT, side: int) -> Iterable[int]:
    # Return empty squares (0..8)
    return (i for i, v in enumerate(s.board) if v == 0)

def apply_move_ttt(s: TTT, mv: int, side: int) -> TTT:
    b = list(s.board)
    b[mv] = side
    return TTT(tuple(b))

def is_terminal_ttt(s: TTT) -> bool:
    return _winner(s.board) != 0 or all(v != 0 for v in s.board)

def evaluate_ttt(s: TTT, side_to_move: int) -> float:
    """
    Perfect play is cheap (9-ply max), but we keep a light heuristic
    for intermediate depths: reward lines still open to X minus those
    open to O. Negamax expects perspective flipping, so return
    side_to_move * raw_score.
    """
    w = _winner(s.board)
    if w == +1: return float("+inf") * (1 if side_to_move == +1 else -1)  # X has won
    if w == -1: return float("+inf") * (1 if side_to_move == -1 else -1)  # O has won
    if all(v != 0 for v in s.board):  # draw
        return 0.0

    # Heuristic: center/corners and "two-in-a-row with empty" are good.
    # Compute raw score from X's POV; negamax will flip by side_to_move.
    raw = 0.0

    # weights
    ONE_IN_ROW = 1.0
    TWO_IN_ROW = 5.0
    CENTER_W = 0.5
    CORNER_W = 0.25

    # Line potentials
    for a,b,c in WINLINES:
        line = (s.board[a], s.board[b], s.board[c])
        sum_line = sum(line)
        empties = line.count(0)
        # If both sides present, line is blocked
        if 1 in line and -1 in line:
            continue
        if empties == 2:
            raw += ONE_IN_ROW * (1 if sum_line > 0 else -1 if sum_line < 0 else 0)
        elif empties == 1:
            raw += TWO_IN_ROW * (1 if sum_line > 0 else -1)

    # Positional: center + corners
    center = s.board[4]
    raw += CENTER_W * (1 if center == 1 else -1 if center == -1 else 0)
    for i in (0,2,6,8):
        raw += CORNER_W * (1 if s.board[i] == 1 else -1 if s.board[i] == -1 else 0)

    return side_to_move * raw  # negamax perspective

def key_ttt(s: TTT, side: int) -> Hashable:
    return (s.board, side)

def order_moves_ttt(s: TTT, moves: Iterable[int], side: int) -> Iterable[int]:
    """
    Simple ordering: center > corners > edges, plus immediate wins/blocks first.
    """
    mlist = list(moves)

    def priority(mv: int) -> int:
        # Try immediate win
        b = list(s.board); b[mv] = side
        if _winner(tuple(b)) == side: return 100
        # Try immediate block
        opp = -side
        b2 = list(s.board); b2[mv] = opp
        if _winner(tuple(b2)) == opp: return 90
        # Positional
        if mv == 4: return 80                      # center
        if mv in (0,2,6,8): return 70              # corners
        return 60                                   # edges

    mlist.sort(key=priority, reverse=True)
    return mlist

# ---------- A tiny convenience wrapper ----------

def best_move_ttt(state: TTT, side_to_move: int, time_budget_s: Optional[float] = None) -> int:
    # Depth equals remaining moves; TTT is tiny, so search to the end.
    depth = sum(1 for v in state.board if v == 0)
    score, mv = iterative_deepening(
        state, max_depth=depth, side_to_move=side_to_move,
        legal_moves=legal_moves_ttt,
        apply_move=apply_move_ttt,
        is_terminal=is_terminal_ttt,
        evaluate=evaluate_ttt,
        key=key_ttt,
        order_moves=order_moves_ttt,
        time_budget_s=time_budget_s,
    )
    # mv is never None unless terminal
    if mv is None:
        raise ValueError("Position is terminal; no legal moves.")
    return mv

def play_demo():
    s = TTT((0,)*9)
    side = +1  # X starts
    print(s.pretty(), "\n")

    while not is_terminal_ttt(s):
        if side == +1:
            mv = best_move_ttt(s, side)
            print(f"AI (X) plays {mv}")
        else:
            # Human O: enter 0..8 for an empty square
            empties = [i for i,v in enumerate(s.board) if v == 0]
            print("Empty squares:", empties)
            mv = int(input("Your move (O): "))
            if mv not in empties:
                print("Illegal; try again."); continue

        s = apply_move_ttt(s, mv, side)
        print(s.pretty(), "\n")
        side = -side

    w = _winner(s.board)
    print("Result:", "X wins" if w==1 else "O wins" if w==-1 else "Draw")

if __name__ == "__main__":
    play_demo()

