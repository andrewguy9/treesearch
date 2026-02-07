from __future__ import annotations
import math
import random
from typing import Callable, Iterable, Hashable, Optional, Tuple, Any, Dict, List

Score = float
_NEG_INF = float("-inf")
_POS_INF = float("inf")

# TT flag constants (avoids silent bugs from typos in bare strings)
EXACT = "EXACT"
LOWERBOUND = "LOWERBOUND"
UPPERBOUND = "UPPERBOUND"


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
    # flag in {EXACT, LOWERBOUND, UPPERBOUND}
    def __init__(self, depth: int, value: Score, flag: str, best_move: Any):
        self.depth = depth
        self.value = value
        self.flag = flag
        self.best_move = best_move

def _softmax_select(scored_moves, temperature, rng=None):
    """Given [(move, score), ...] and temperature, select a move.

    temperature=0 is deterministic (highest score, first among ties).
    temperature>0 uses numerically stable softmax sampling.
    """
    if not scored_moves:
        raise ValueError("No moves to select from")
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if temperature <= 0:
        return max(scored_moves, key=lambda ms: ms[1])
    max_s = max(s for _, s in scored_moves)
    weights = [math.exp((s - max_s) / temperature) for _, s in scored_moves]
    total = sum(weights)
    probs = [w / total for w in weights]
    if rng is None:
        rng = random.Random()
    r = rng.random()
    cumulative = 0.0
    for (mv, sc), p in zip(scored_moves, probs):
        cumulative += p
        if r <= cumulative:
            return mv, sc
    return scored_moves[-1]  # float rounding guard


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
    Negamax with alpha-beta pruning, PVS, and optional transposition table.

    Parameters
    ----------
    state : Any
        The current game state.
    depth : int
        Maximum search depth (0 returns the static evaluation).
    alpha, beta : float
        The search window.  Pass ``(-inf, +inf)`` for a full-width search.
    side_to_move : int
        ``+1`` for the maximizing player, ``-1`` for the minimizer.
        Negamax folds the opponent's perspective into a sign flip.
    legal_moves : (state, side_to_move) -> Iterable[move]
        Yields legal moves for the current player.
    apply_move : (state, move, side_to_move) -> state
        Returns the new state after *side_to_move* plays *move*.
    is_terminal : (state) -> bool
        True if the position is a game-over state.
    evaluate : (state, side_to_move) -> float
        Heuristic evaluation **from the perspective of** *side_to_move*.
    key : (state, side_to_move) -> Hashable, optional
        Position key for the transposition table.  Must include
        *side_to_move* if the evaluation is side-dependent.  Required if
        *transposition* is provided.
    order_moves : (state, moves, side_to_move) -> Iterable[move], optional
        Re-orders moves to improve pruning (best-first).
    transposition : dict, optional
        Pass an empty ``{}`` to enable the transposition table.  The same
        dict can be shared across calls (e.g. iterative deepening).
    stats : dict, optional
        Populated with ``nodes``, ``tt_hits``, and ``cutoffs`` after the
        search completes.  You can also pass a ``SearchStats`` instance
        for lower overhead on the hot path.

    Returns
    -------
    (score, best_move) : tuple
        *best_move* is ``None`` at leaf / terminal nodes.
    """
    use_tt = transposition is not None and key is not None
    has_order_moves = order_moves is not None

    # Use slotted stats object on the hot path; bridge to caller dict after.
    st = stats if isinstance(stats, SearchStats) else SearchStats()

    def _search(state, depth, alpha, beta, side_to_move):
        st.nodes += 1

        if use_tt:
            k = key(state, side_to_move)
            entry = transposition.get(k)
            if entry is not None and entry.depth >= depth:
                if entry.flag is EXACT:
                    st.tt_hits += 1
                    return entry.value, entry.best_move
                elif entry.flag is LOWERBOUND:
                    alpha = max(alpha, entry.value)
                elif entry.flag is UPPERBOUND:
                    beta = min(beta, entry.value)
                if alpha >= beta:
                    st.tt_hits += 1
                    return entry.value, entry.best_move

        if depth <= 0 or is_terminal(state):
            return evaluate(state, side_to_move), None

        moves = list(legal_moves(state, side_to_move))
        if not moves:
            return evaluate(state, side_to_move), None
        if has_order_moves:
            moves = list(order_moves(state, moves, side_to_move))

        best_value, best_move = _NEG_INF, None
        original_alpha = alpha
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
            if value > best_value or best_move is None:
                best_value, best_move = value, mv
            alpha = max(alpha, value)
            if alpha >= beta:
                st.cutoffs += 1
                break

        if use_tt:
            flag = EXACT
            if best_value <= original_alpha:
                flag = UPPERBOUND
            elif best_value >= beta:
                flag = LOWERBOUND
            transposition[k] = TTEntry(depth, best_value, flag, best_move)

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
    Iterative-deepening wrapper around ``negamax_alpha_beta``.

    Searches from depth 1 up to *max_depth*, sharing a transposition table
    across iterations so that shallower results accelerate deeper searches.

    Parameters
    ----------
    state, side_to_move, legal_moves, apply_move, is_terminal, evaluate,
    key, order_moves
        Same as ``negamax_alpha_beta``.
    max_depth : int
        Maximum depth to reach (must be >= 1).
    time_budget_s : float, optional
        Wall-clock seconds.  The search stops after the first completed
        depth whose elapsed time exceeds this budget.
    aspiration_delta : float, optional
        Enables aspiration windows.  Each depth after the first is searched
        with a window of ``prev_score ± delta``.  On a fail-high or
        fail-low the window widens (at most two retries, then full width).
        Best when scores are stable between depths; leave ``None`` when
        scores swing widely or the evaluator returns ``±inf`` for
        non-terminal states.
    on_depth : callable, optional
        ``on_depth(stats_dict)`` is called after each completed depth.
        The dict contains ``depth``, ``score``, ``best_move``, ``nodes``,
        ``tt_hits``, ``cutoffs``, ``elapsed``, and ``tt_size``.
    stats : dict, optional
        Updated in-place with the same keys as the *on_depth* dict.

    Returns
    -------
    (score, best_move) : tuple
    """
    import time
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")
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

    return best


def iterative_deepening_scored(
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
    temperature: float = 0.0,
    rng: random.Random | None = None,
) -> Tuple[Score, Any, List[Tuple[Any, Score]]]:
    """
    Iterative-deepening search that scores **every** root move at each depth.

    Unlike ``iterative_deepening`` (which prunes between root moves via
    alpha-beta), this function calls ``negamax_alpha_beta`` once per root
    move with a full ``(-inf, +inf)`` window, giving exact scores for all
    legal moves.  The shared transposition table means shallower iterations
    populate the table, making deeper per-move searches fast.

    Parameters
    ----------
    state, side_to_move, max_depth, legal_moves, apply_move, is_terminal,
    evaluate, key, order_moves, time_budget_s, on_depth, stats
        Same as ``iterative_deepening``.  The *on_depth* dict also
        includes a ``scored_moves`` key with the full ``[(move, score), ...]``
        list for that depth.
    temperature : float
        ``0`` (default) is deterministic — returns the highest-scored move.
        ``> 0`` applies softmax sampling so higher-scored moves are more
        likely, with *temperature* controlling diversity.
    rng : random.Random, optional
        RNG instance for reproducible softmax sampling.

    Returns
    -------
    (selected_score, selected_move, scored_moves) : tuple
        ``scored_moves`` is the ``[(move, score), ...]`` list from the
        last completed depth.
    """
    import time
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")
    if stats is None:
        stats = {}
    start = time.time()
    tt = {}
    st = SearchStats()

    moves = list(legal_moves(state, side_to_move))
    if not moves:
        raise ValueError("No legal moves")

    scored: List[Tuple[Any, Score]] = [(mv, 0.0) for mv in moves]

    for d in range(1, max_depth + 1):
        depth_scored: List[Tuple[Any, Score]] = []
        for mv in moves:
            child = apply_move(state, mv, side_to_move)
            score, _ = negamax_alpha_beta(
                child, d - 1, _NEG_INF, _POS_INF, -side_to_move,
                legal_moves=legal_moves,
                apply_move=apply_move,
                is_terminal=is_terminal,
                evaluate=evaluate,
                key=key,
                order_moves=order_moves,
                transposition=tt,
                stats=st,
            )
            depth_scored.append((mv, -score))

        scored = depth_scored

        best_mv, best_sc = max(scored, key=lambda x: x[1])
        st.to_dict(stats)
        stats["depth"] = d
        stats["score"] = best_sc
        stats["best_move"] = best_mv
        stats["scored_moves"] = list(scored)
        stats["elapsed"] = time.time() - start
        stats["tt_size"] = len(tt)
        if on_depth is not None:
            on_depth(stats)
        if time_budget_s is not None and (time.time() - start) > time_budget_s:
            break

    sel_mv, sel_sc = _softmax_select(scored, temperature, rng)
    return sel_sc, sel_mv, scored
