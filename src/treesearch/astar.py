from typing import Callable, Iterable, Hashable, Any, Optional, Tuple, List, Dict
import heapq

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
) -> Tuple[float, List[Any], List[Any]]:
    """
    Returns (total_cost, states, moves) from start to a goal using A*.
    - key(state) -> Hashable used for the closed set (defaults to state itself).
    - heuristic must be admissible (never overestimates remaining cost).
    - move_cost must be non-negative.
    Raises ValueError if no solution or expansion limit is exceeded.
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
            return g_score[k], states, moves

        expanded += 1
        if max_expansions is not None and expanded > max_expansions:
            raise ValueError("A* exceeded expansion limit")

        for mv in legal_moves(state):
            child = apply_move(state, mv)
            ck = key(child)
            ng = g_score[k] + move_cost(state, mv)
            if ng < g_score.get(ck, float("inf")):
                g_score[ck] = ng
                parent[ck] = (k, state, mv)
                counter += 1
                heapq.heappush(openh, (ng + heuristic(child), ng, counter, child))

    raise ValueError("No solution")
