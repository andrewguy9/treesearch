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
    """
    Depth-first branch-and-bound.

    Explores the search tree depth-first, pruning any branch whose
    ``f = g + h`` meets or exceeds the best solution found so far.
    Progressively tightens the bound as better solutions are discovered.

    Parameters
    ----------
    start_state, is_goal, legal_moves, apply_move
        Same as ``astar``.
    move_cost : (state, move) -> float
        Edge cost (>= 0).  Defaults to 1.0.
    heuristic : (state) -> float
        Admissible estimate of remaining cost.  Defaults to 0.0.
    time_budget_s : float, optional
        Wall-clock seconds.  Returns ``(TIME, best)`` when exceeded.
    on_improvement : callable, optional
        ``on_improvement((cost, states, moves))`` is called each time a
        cheaper solution is discovered.

    Returns
    -------
    (status, result) : tuple
        *status* is ``OK``, ``TIME``, or ``NOSOLUTION``.
        *result* is ``(total_cost, states, moves)`` when a solution was
        found, otherwise ``None``.

    Notes
    -----
    Unlike ``astar``, DFBnB is a **tree search** — it does not maintain a
    closed set.  On graphs with cycles this means it may loop forever.
    Use it on DAGs or trees, or ensure *legal_moves* prevents revisiting.
    """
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
