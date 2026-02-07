"""Nim — take 1-3 stones; whoever takes the last stone wins.

Demonstrates ``negamax_alpha_beta`` and ``iterative_deepening`` on a
fully solved combinatorial game (positions with n % 4 == 1 are losing
for the player to move).

Usage::

    python examples/nim.py
"""

from dataclasses import dataclass
from treesearch import iterative_deepening, negamax_alpha_beta

@dataclass(frozen=True)
class Nim:
    stones: int

def legal_moves_nim(s: Nim, side: int):
    take_max = min(3, s.stones)
    return range(1, take_max + 1)

def apply_move_nim(s: Nim, mv: int, side: int) -> Nim:
    return Nim(s.stones - mv)

def is_terminal_nim(s: Nim) -> bool:
    return s.stones == 0

def evaluate_nim(s: Nim, side: int) -> float:
    # If terminal, the *previous* side took the last stone and won.
    if is_terminal_nim(s):
        return float("-inf")  # No moves left: current side loses
    # Simple heuristic: positions that are 1 mod 4 are losing with perfect play.
    return 1.0 if (s.stones % 4) != 1 else -1.0

def key_nim(s: Nim, side: int):
    return (s.stones, side)

if __name__ == "__main__":
    # Try it:
    start = Nim(17)
    score, best_move = negamax_alpha_beta(
        start, depth=20, alpha=float("-inf"), beta=float("inf"), side_to_move=+1,
        legal_moves=legal_moves_nim,
        apply_move=apply_move_nim,
        is_terminal=is_terminal_nim,
        evaluate=evaluate_nim,
        key=key_nim,
    )
    print("Best move from 17:", best_move, "score:", score)

    # Or with iterative deepening (reusing a TT and better in complex games):
    score, best_move = iterative_deepening(
        start, max_depth=20, side_to_move=+1,
        legal_moves=legal_moves_nim,
        apply_move=apply_move_nim,
        is_terminal=is_terminal_nim,
        evaluate=evaluate_nim,
        key=key_nim,
    )
    print("ID best move:", best_move, "score:", score)
