from typing import Callable, Iterable, Any, Optional, Tuple, List
import time
INF = float("inf")

# Status constants (avoids silent bugs from typos in bare strings)
OK = "OK"
TIME = "TIME"
NOSOLUTION = "NOSOLUTION"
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
    Returns (status, result):
      - status in {OK, TIME, NOSOLUTION}
      - result is (total_cost, states, moves) if found
    Notes:
      - With admissible h, the first solution found (when bound reaches optimum) is optimal.
      - You can stop on time and still have an incumbent if any goal was seen.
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
