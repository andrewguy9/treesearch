from typing import Callable, Iterable, Hashable, Any, Optional, Tuple, List, Dict
import heapq

# Status constants (shared with ida_star and dfbnb)
OK = "OK"
NOSOLUTION = "NOSOLUTION"
LIMIT = "LIMIT"

def astar(
    start_state: Any,
    is_goal: Callable[[Any], bool],
    legal_moves: Callable[[Any], Iterable[Any]],
    apply_move: Callable[[Any, Any], Any],
    *,
    move_cost: Callable[[Any, Any], float] = lambda s, m: 1.0,
    heuristic: Callable[[Any], float] = lambda s: 0.0,
    key: Optional[Callable[[Any], Hashable]] = None,
    max_expansions: Optional[int] = None,
) -> Tuple[str, Optional[Tuple[float, List[Any], List[Any]]]]:
    """
    A* graph search.

    Finds a minimum-cost path from *start_state* to a state satisfying
    *is_goal*, using a best-first strategy guided by ``f = g + h``.

    Parameters
    ----------
    start_state : Any
        The initial state.
    is_goal : (state) -> bool
        Returns ``True`` for goal states.
    legal_moves : (state) -> Iterable[move]
        Yields moves available from *state*.
    apply_move : (state, move) -> state
        Returns the successor state.
    move_cost : (state, move) -> float
        Edge cost (must be >= 0).  Defaults to 1.0 per move.
    heuristic : (state) -> float
        Admissible estimate of remaining cost (never overestimates).
        Defaults to 0.0 (equivalent to Dijkstra).
    key : (state) -> Hashable, optional
        Deduplication key for the closed set.  Defaults to the state
        itself, which must then be hashable.
    max_expansions : int, optional
        Safety cap on the number of node expansions.

    Returns
    -------
    (status, result) : tuple
        *status* is ``OK``, ``NOSOLUTION``, or ``LIMIT``.
        *result* is ``(total_cost, states, moves)`` when ``status == OK``,
        otherwise ``None``.
    """
    if key is None:
        key = lambda s: s

    openh: List[Tuple[float, float, int, Any]] = []
    g_score: Dict[Hashable, float] = {}
    parent: Dict[Hashable, Tuple[Hashable, Any, Any]] = {}  # child_key -> (parent_key, parent_state, move)

    start_k = key(start_state)
    g_score[start_k] = 0.0
    counter = 0
    heapq.heappush(openh, (heuristic(start_state), 0.0, counter, start_state))

    expanded = 0
    while openh:
        f, g, _, state = heapq.heappop(openh)
        k = key(state)

        if g > g_score.get(k, float("inf")):
            continue  # stale entry — g-score was improved after this push

        if is_goal(state):
            # Reconstruct path
            states, moves = [state], []
            cur = k
            while cur in parent:
                pk, pstate, mv = parent[cur]
                states.append(pstate)
                moves.append(mv)
                cur = pk
            states.reverse(); moves.reverse()
            return (OK, (g_score[k], states, moves))

        expanded += 1
        if max_expansions is not None and expanded > max_expansions:
            return (LIMIT, None)

        for mv in legal_moves(state):
            child = apply_move(state, mv)
            ck = key(child)
            ng = g_score[k] + move_cost(state, mv)
            if ng < g_score.get(ck, float("inf")):
                g_score[ck] = ng
                parent[ck] = (k, state, mv)
                counter += 1
                heapq.heappush(openh, (ng + heuristic(child), ng, counter, child))

    return (NOSOLUTION, None)
