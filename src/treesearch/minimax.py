from __future__ import annotations
from typing import Callable, Iterable, Optional, Tuple, Any

Score = float
_NEG_INF = float("-inf")


def plain_minimax(
    state: Any,
    depth: int,
    side_to_move: int,
    *,
    legal_moves: Callable[[Any, int], Iterable[Any]],
    apply_move: Callable[[Any, Any, int], Any],
    is_terminal: Callable[[Any], bool],
    evaluate: Callable[[Any, int], Score],
) -> Tuple[Score, Optional[Any]]:
    """
    Brute-force negamax with no pruning, no transposition table, no PVS.

    Useful as a correctness reference: the result of ``negamax_alpha_beta``
    should always match ``plain_minimax`` for the same position and depth.
    Any divergence indicates a bug in the optimized search.

    Returns (score, best_move).  At a leaf or terminal node, best_move is None.
    """
    if depth <= 0 or is_terminal(state):
        return evaluate(state, side_to_move), None
    moves = list(legal_moves(state, side_to_move))
    if not moves:
        return evaluate(state, side_to_move), None
    best_value: Score = _NEG_INF
    best_move = None
    for mv in moves:
        child = apply_move(state, mv, side_to_move)
        value, _ = plain_minimax(
            child, depth - 1, -side_to_move,
            legal_moves=legal_moves, apply_move=apply_move,
            is_terminal=is_terminal, evaluate=evaluate,
        )
        value = -value
        if value > best_value:
            best_value, best_move = value, mv
    return best_value, best_move
