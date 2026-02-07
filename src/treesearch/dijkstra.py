"""Brute-force Dijkstra (uniform-cost search) — correctness oracle for A*."""

import heapq

# Status constants (shared with astar, ida_star, dfbnb)
OK = "OK"
NOSOLUTION = "NOSOLUTION"


def dijkstra(start_state, is_goal, legal_moves, apply_move, *,
                   move_cost=lambda s, m: 1.0, key=None):
    """
    Uniform-cost search (Dijkstra's algorithm).

    Equivalent to ``astar`` with ``heuristic=0``.  Useful as a correctness
    oracle: the result should always match ``astar`` with any admissible
    heuristic.

    Parameters
    ----------
    start_state, is_goal, legal_moves, apply_move
        Same as ``astar``.
    move_cost : (state, move) -> float
        Edge cost (>= 0).  Defaults to 1.0.
    key : (state) -> Hashable, optional
        Deduplication key.  Defaults to the state itself.

    Returns
    -------
    (status, result) : tuple
        *status* is ``OK`` or ``NOSOLUTION``.
        *result* is ``(total_cost, states, moves)`` when ``status == OK``,
        otherwise ``None``.
    """
    if key is None:
        key = lambda s: s

    # (g, tiebreak_counter, state)
    heap = []
    g_score = {}
    parent = {}  # child_key -> (parent_key, parent_state, move)

    start_k = key(start_state)
    g_score[start_k] = 0.0
    counter = 0
    heapq.heappush(heap, (0.0, counter, start_state))

    while heap:
        g, _, state = heapq.heappop(heap)
        k = key(state)

        if g > g_score.get(k, float("inf")):
            continue  # stale entry

        if is_goal(state):
            states, moves = [state], []
            cur = k
            while cur in parent:
                pk, pstate, mv = parent[cur]
                states.append(pstate)
                moves.append(mv)
                cur = pk
            states.reverse()
            moves.reverse()
            return (OK, (g_score[k], states, moves))

        for mv in legal_moves(state):
            child = apply_move(state, mv)
            ck = key(child)
            ng = g_score[k] + move_cost(state, mv)
            if ng < g_score.get(ck, float("inf")):
                g_score[ck] = ng
                parent[ck] = (k, state, mv)
                counter += 1
                heapq.heappush(heap, (ng, counter, child))

    return (NOSOLUTION, None)
