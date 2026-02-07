from __future__ import annotations
from typing import Callable, Iterable, Hashable, Optional, Tuple, Any, Dict, List

Score = float
_NEG_INF = float("-inf")
_POS_INF = float("inf")


class SearchStats:
    """Lightweight slotted counters for the hot path."""
    __slots__ = ("nodes", "tt_hits", "cutoffs")
    def __init__(self):
        self.nodes = 0
        self.tt_hits = 0
        self.cutoffs = 0

    def to_dict(self, d: dict) -> None:
        """Merge counters into a user-facing dict."""
        d["nodes"] = self.nodes
        d["tt_hits"] = self.tt_hits
        d["cutoffs"] = self.cutoffs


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
    use_tt = transposition is not None and key is not None
    if order_moves is None:
        order_moves = lambda s, m, side: m

    # Use slotted stats object on the hot path; bridge to caller dict after.
    st = stats if isinstance(stats, SearchStats) else SearchStats()

    def _search(state, depth, alpha, beta, side_to_move):
        st.nodes += 1

        if use_tt:
            k = key(state, side_to_move)
            entry = transposition.get(k)
            if entry is not None and entry.depth >= depth:
                if entry.flag == "EXACT":
                    st.tt_hits += 1
                    return entry.value, entry.best_move
                elif entry.flag == "LOWERBOUND":
                    alpha = max(alpha, entry.value)
                elif entry.flag == "UPPERBOUND":
                    beta = min(beta, entry.value)
                if alpha >= beta:
                    st.tt_hits += 1
                    return entry.value, entry.best_move

        if depth == 0 or is_terminal(state):
            return evaluate(state, side_to_move), None

        moves = list(legal_moves(state, side_to_move))
        if not moves:
            return evaluate(state, side_to_move), None
        moves = list(order_moves(state, moves, side_to_move))

        best_value, best_move = _NEG_INF, None
        a0 = alpha
        for i, mv in enumerate(moves):
            child = apply_move(state, mv, side_to_move)
            if i == 0:
                # First move: full window search
                value, _ = _search(child, depth - 1, -beta, -alpha, -side_to_move)
                value = -value
            else:
                # PVS: zero-window probe (skip if alpha is -inf — the
                # null window degenerates to (inf, inf) in float arithmetic)
                if alpha > _NEG_INF:
                    value, _ = _search(child, depth - 1, -alpha - 1, -alpha, -side_to_move)
                    value = -value
                    if alpha < value < beta:
                        # Probe failed high — re-search with full window
                        value, _ = _search(child, depth - 1, -beta, -alpha, -side_to_move)
                        value = -value
                else:
                    value, _ = _search(child, depth - 1, -beta, -alpha, -side_to_move)
                    value = -value
            if value > best_value:
                best_value, best_move = value, mv
            alpha = max(alpha, value)
            if alpha >= beta:
                st.cutoffs += 1
                break

        if use_tt:
            flag = "EXACT"
            if best_value <= a0:
                flag = "UPPERBOUND"
            elif best_value >= beta:
                flag = "LOWERBOUND"
            transposition[key(state, side_to_move)] = TTEntry(depth, best_value, flag, best_move)

        return best_value, best_move

    result = _search(state, depth, alpha, beta, side_to_move)

    # Sync counters back to caller's dict (skip if caller passed SearchStats directly)
    if stats is not None and not isinstance(stats, SearchStats):
        st.to_dict(stats)

    return result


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
    aspiration_delta: float | None = None,
    on_depth: Optional[Callable[[Dict[str, Any]], None]] = None,
    stats: Optional[Dict[str, Any]] = None,
):
    """
    Iterative-deepening wrapper around negamax_alpha_beta.

    ``aspiration_delta`` enables aspiration windows.  When set, each depth
    after the first is searched with a narrow window of ``prev_score ±
    delta`` instead of ``(-inf, +inf)``.  On a fail-high or fail-low the
    window is reopened to a full search (at most two retries per depth).

    **When to use aspiration windows:**

    - Evaluation scores are *relatively stable* between successive depths
      (typical of mid- and late-game positions with a well-tuned heuristic).
    - A transposition table and good move ordering are already in place, so
      the narrow window can produce fast cutoffs.

    **When NOT to use them (leave ``aspiration_delta=None``):**

    - Scores swing widely between depths (e.g. early game with a coarse
      heuristic).  Re-searches caused by frequent window failures can make
      the search *slower* — up to 15 % worse in degenerate cases.
    - The evaluation function returns extreme values (``±inf``) for
      non-terminal states, making the window meaningless.

    A reasonable starting delta is 50 for evaluations in the
    hundreds-of-points range; tune to your evaluation scale.
    """
    import time
    if stats is None:
        stats = {}
    start = time.time()
    tt = {}
    best = None
    # Use a single SearchStats across all depths so counters accumulate
    st = SearchStats()

    prev_score = None

    for d in range(1, max_depth + 1):
        if aspiration_delta is not None and prev_score is not None \
                and prev_score not in (_NEG_INF, _POS_INF):
            alpha = prev_score - aspiration_delta
            beta = prev_score + aspiration_delta
            # Widen on fail; at most 2 retries then full window
            for _attempt in range(3):
                best = negamax_alpha_beta(
                    state, d, alpha, beta, side_to_move,
                    legal_moves=legal_moves,
                    apply_move=apply_move,
                    is_terminal=is_terminal,
                    evaluate=evaluate,
                    key=key,
                    order_moves=order_moves,
                    transposition=tt,
                    stats=st,
                )
                score = best[0]
                if score <= alpha:
                    alpha = _NEG_INF
                elif score >= beta:
                    beta = _POS_INF
                else:
                    break
        else:
            best = negamax_alpha_beta(
                state, d, _NEG_INF, _POS_INF, side_to_move,
                legal_moves=legal_moves,
                apply_move=apply_move,
                is_terminal=is_terminal,
                evaluate=evaluate,
                key=key,
                order_moves=order_moves,
                transposition=tt,
                stats=st,
            )
            score = best[0]

        prev_score = score
        st.to_dict(stats)
        stats["depth"] = d
        stats["score"] = score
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
            state, 1, _NEG_INF, _POS_INF, side_to_move,
            legal_moves=legal_moves,
            apply_move=apply_move,
            is_terminal=is_terminal,
            evaluate=evaluate,
            key=key,
            order_moves=order_moves,
            transposition=tt,
            stats=st,
        )
        st.to_dict(stats)
    return best
