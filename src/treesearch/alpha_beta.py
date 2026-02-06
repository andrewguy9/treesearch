from __future__ import annotations
from typing import Callable, Iterable, Hashable, Optional, Tuple, Any, Dict, List

Score = float

class TTEntry:
    __slots__ = ("depth", "value", "flag", "best_move")
    # flag in {"EXACT", "LOWERBOUND", "UPPERBOUND"}
    def __init__(self, depth: int, value: Score, flag: str, best_move: Any):
        self.depth = depth
        self.value = value
        self.flag = flag
        self.best_move = best_move

def negamax_alpha_beta(
    state: Any,
    depth: int,
    alpha: Score,
    beta: Score,
    side_to_move: int,
    *,
    legal_moves: Callable[[Any, int], Iterable[Any]],
    apply_move: Callable[[Any, Any, int], Any],
    is_terminal: Callable[[Any], bool],
    evaluate: Callable[[Any, int], Score],
    key: Optional[Callable[[Any, int], Hashable]] = None,
    order_moves: Optional[Callable[[Any, Iterable[Any], int], Iterable[Any]]] = None,
    transposition: Optional[Dict[Hashable, TTEntry]] = None,
    stats: Optional[Dict[str, Any]] = None,
) -> Tuple[Score, Optional[Any]]:
    """
    Generic negamax with alpha-beta pruning.
    - `side_to_move` should be +1 for the maximizing player and -1 for the minimizing player.
      (Negamax folds min's perspective into a sign flip.)
    - `evaluate(state, side_to_move)` returns a score from the perspective of `side_to_move`.
    - `apply_move(state, move, side_to_move)` returns the *new* state after `side_to_move` plays `move`.
    - `legal_moves(state, side_to_move)` yields legal moves for the current player.
    - `order_moves` (optional) can reorder moves to improve pruning.
    - `key` (optional) must produce a hashable position key; include side_to_move if needed.
    - `transposition` (optional) pass a dict to enable a transposition table.
    Returns (best_score, best_move). At leaf/terminal, best_move is None.
    """
    # Default stats to unused dict to eliminate per-node None checks
    if stats is None:
        stats = {}
    # Single bool for TT guard instead of two-part `is not None` checks
    use_tt = transposition is not None and key is not None
    # Default order_moves to identity so inner loop calls unconditionally
    if order_moves is None:
        order_moves = lambda s, m, side: m

    def _search(state, depth, alpha, beta, side_to_move):
        stats["nodes"] = stats.get("nodes", 0) + 1

        if use_tt:
            k = key(state, side_to_move)
            entry = transposition.get(k)
            if entry is not None and entry.depth >= depth:
                if entry.flag == "EXACT":
                    stats["tt_hits"] = stats.get("tt_hits", 0) + 1
                    return entry.value, entry.best_move
                elif entry.flag == "LOWERBOUND":
                    alpha = max(alpha, entry.value)
                elif entry.flag == "UPPERBOUND":
                    beta = min(beta, entry.value)
                if alpha >= beta:
                    stats["tt_hits"] = stats.get("tt_hits", 0) + 1
                    return entry.value, entry.best_move

        if depth == 0 or is_terminal(state):
            return evaluate(state, side_to_move), None

        moves = list(legal_moves(state, side_to_move))
        if not moves:
            return evaluate(state, side_to_move), None
        moves = list(order_moves(state, moves, side_to_move))

        best_value, best_move = float("-inf"), None
        a0 = alpha
        for mv in moves:
            child = apply_move(state, mv, side_to_move)
            value, _ = _search(child, depth - 1, -beta, -alpha, -side_to_move)
            value = -value
            if value > best_value:
                best_value, best_move = value, mv
            alpha = max(alpha, value)
            if alpha >= beta:
                stats["cutoffs"] = stats.get("cutoffs", 0) + 1
                break

        if use_tt:
            flag = "EXACT"
            if best_value <= a0:
                flag = "UPPERBOUND"
            elif best_value >= beta:
                flag = "LOWERBOUND"
            transposition[key(state, side_to_move)] = TTEntry(depth, best_value, flag, best_move)

        return best_value, best_move

    return _search(state, depth, alpha, beta, side_to_move)


def iterative_deepening(
    state,
    max_depth: int,
    side_to_move: int,
    *,
    legal_moves,
    apply_move,
    is_terminal,
    evaluate,
    key=None,
    order_moves=None,
    time_budget_s: float | None = None,
    on_depth: Optional[Callable[[Dict[str, Any]], None]] = None,
    stats: Optional[Dict[str, Any]] = None,
):
    import time
    if stats is None:
        stats = {}
    start = time.time()
    tt = {}
    best = None

    for d in range(1, max_depth + 1):
        best = negamax_alpha_beta(
            state, d, float("-inf"), float("inf"), side_to_move,
            legal_moves=legal_moves,
            apply_move=apply_move,
            is_terminal=is_terminal,
            evaluate=evaluate,
            key=key,
            order_moves=order_moves,
            transposition=tt,
            stats=stats,
        )
        stats["depth"] = d
        stats["score"] = best[0]
        stats["best_move"] = best[1]
        stats["elapsed"] = time.time() - start
        stats["tt_size"] = len(tt)
        if on_depth is not None:
            on_depth(stats)
        if time_budget_s is not None and (time.time() - start) > time_budget_s:
            break

    if best is None:
        # Extremely tight budget edge case: at least do depth=1 once.
        best = negamax_alpha_beta(
            state, 1, float("-inf"), float("inf"), side_to_move,
            legal_moves=legal_moves,
            apply_move=apply_move,
            is_terminal=is_terminal,
            evaluate=evaluate,
            key=key,
            order_moves=order_moves,
            transposition=tt,
            stats=stats,
        )
    return best
