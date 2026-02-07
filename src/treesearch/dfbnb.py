from typing import Any, Callable, List, Optional, Tuple

INF = float("inf")

# Status constants (avoids silent bugs from typos in bare strings)
OK = "OK"
TIME = "TIME"
NOSOLUTION = "NOSOLUTION"

class _BudgetExhausted(Exception):
    """Internal signal — not caught by user code."""

def dfbnb(
    start_state, is_goal, legal_moves, apply_move,
    *, move_cost: Callable[[Any, Any], float] = lambda s, m: 1.0,
    heuristic: Callable[[Any], float] = lambda s: 0.0,
    time_budget_s: Optional[float]=None,
    on_improvement: Optional[Callable[[Tuple[float, List[Any], List[Any]]], None]] = None
) -> Tuple[str, Optional[Tuple[float, List[Any], List[Any]]]]:
    import time
    start_time = time.time()
    best_cost = INF
    best = None
    path=[start_state]; moves: List[Any]=[]

    def dfs(state, g):
        nonlocal best_cost, best
        if time_budget_s is not None and (time.time()-start_time)>time_budget_s:
            raise _BudgetExhausted
        f = g + heuristic(state)
        if f >= best_cost:  # branch-and-bound prune
            return
        if is_goal(state):
            best_cost = g; best = (g, list(path), list(moves))
            if on_improvement: on_improvement(best)
            return
        # (Optional) add move ordering that reduces f first for stronger pruning
        for mv in legal_moves(state):
            child = apply_move(state, mv)
            path.append(child); moves.append(mv)
            dfs(child, g + move_cost(state, mv))
            path.pop(); moves.pop()

    try:
        dfs(start_state, 0.0)
        return (OK if best is not None else NOSOLUTION, best)
    except _BudgetExhausted:
        return (TIME, best)
