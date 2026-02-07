from typing import Callable, Iterable, Any, Optional, Tuple, List
import time

from treesearch._status import OK, TIME, NOSOLUTION

INF = float("inf")
_FOUND = "FOUND"  # internal DFS sentinel

class _BudgetExhausted(Exception):
    """Internal signal — not caught by user code."""

def ida_star(
    start_state: Any,
    is_goal: Callable[[Any], bool],
    legal_moves: Callable[[Any], Iterable[Any]],
    apply_move: Callable[[Any, Any], Any],
    *,
    move_cost: Callable[[Any, Any], float] = lambda s, m: 1.0,
    heuristic: Callable[[Any], float] = lambda s: 0.0,
    time_budget_s: Optional[float] = None,
    on_improvement: Optional[Callable[[Tuple[float, List[Any], List[Any]]], None]] = None,
) -> Tuple[str, Optional[Tuple[float, List[Any], List[Any]]]]:
    """
    Iterative-deepening A* (IDA*).

    Memory-efficient alternative to ``astar``: uses DFS with an
    increasing f-cost threshold, so memory is linear in solution depth
    rather than the size of the open set.

    Parameters
    ----------
    start_state, is_goal, legal_moves, apply_move
        Same as ``astar``.
    move_cost : (state, move) -> float
        Edge cost (>= 0).  Defaults to 1.0.
    heuristic : (state) -> float
        Admissible estimate of remaining cost.  Defaults to 0.0.
    time_budget_s : float, optional
        Wall-clock seconds.  Returns ``(TIME, best)`` when exceeded,
        where *best* may be ``None`` or the best incumbent found so far.
    on_improvement : callable, optional
        ``on_improvement((cost, states, moves))`` is called each time a
        cheaper solution is discovered.

    Returns
    -------
    (status, result) : tuple
        *status* is ``OK``, ``TIME``, or ``NOSOLUTION``.
        *result* is ``(total_cost, states, moves)`` when a solution was
        found (even under ``TIME``), otherwise ``None``.

    Notes
    -----
    With an admissible heuristic the first solution found at each
    threshold is optimal, so the final incumbent is always optimal when
    ``status == OK``.

    Like ``dfbnb``, IDA* is a **tree search** — it does not maintain a
    closed set.  On graphs with cycles it may loop forever.  Use it on
    DAGs or trees, or ensure *legal_moves* prevents revisiting.
    """
    start_time = time.time()
    bound = heuristic(start_state)
    path: List[Any] = [start_state]
    moves: List[Any] = []

    best: Optional[Tuple[float, List[Any], List[Any]]] = None  # (g, states, moves)

    def timed_out() -> bool:
        return (time_budget_s is not None) and (time.time() - start_time > time_budget_s)

    def dfs(state: Any, g: float, bound: float):
        nonlocal best
        f = g + heuristic(state)
        if f > bound:
            return f
        if is_goal(state):
            cand = (g, list(path), list(moves))
            # Update incumbent and notify
            if best is None or g < best[0]:
                best = cand
                if on_improvement: on_improvement(cand)
            return _FOUND
        if timed_out():
            raise _BudgetExhausted

        min_excess = INF
        for mv in legal_moves(state):
            child = apply_move(state, mv)
            path.append(child); moves.append(mv)
            t = dfs(child, g + move_cost(state, mv), bound)
            path.pop(); moves.pop()
            if t == _FOUND:
                return _FOUND
            if isinstance(t, (int, float)) and t < min_excess:
                min_excess = t
        return min_excess

    while True:
        try:
            t = dfs(start_state, 0.0, bound)
        except _BudgetExhausted:
            return (TIME, best)
        if t == _FOUND:
            return (OK, best)
        if t == INF:
            return (NOSOLUTION, best)
        bound = t  # next threshold: minimum f that exceeded current bound
