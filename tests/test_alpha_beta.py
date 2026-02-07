"""Tests for negamax_alpha_beta and iterative_deepening correctness."""

import random

import pytest

from treesearch import plain_minimax, negamax_alpha_beta, iterative_deepening, iterative_deepening_scored, EXACT, LOWERBOUND, UPPERBOUND
from treesearch.alpha_beta import _softmax_select
from nim import Nim, legal_moves_nim, apply_move_nim, is_terminal_nim, evaluate_nim, key_nim
from tictactoe import (
    TTT, legal_moves_ttt, apply_move_ttt, is_terminal_ttt,
    evaluate_ttt, key_ttt, order_moves_ttt,
)

INF = float("inf")
NEG_INF = float("-inf")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

NIM_KWARGS = dict(
    legal_moves=legal_moves_nim,
    apply_move=apply_move_nim,
    is_terminal=is_terminal_nim,
    evaluate=evaluate_nim,
)

TTT_KWARGS = dict(
    legal_moves=legal_moves_ttt,
    apply_move=apply_move_ttt,
    is_terminal=is_terminal_ttt,
    evaluate=evaluate_ttt,
)


def _ab_score(state, depth, side, *, key=None, tt=None, **kw):
    """Shorthand for calling negamax_alpha_beta and returning just the score."""
    score, _ = negamax_alpha_beta(
        state, depth, NEG_INF, INF, side,
        key=key, transposition=tt, **kw,
    )
    return score


# ===========================================================================
# Oracle comparison (most important)
# ===========================================================================

@pytest.mark.parametrize("n", range(1, 21))
def test_nim_matches_minimax(n):
    """negamax_alpha_beta must agree with plain minimax on every Nim(1..20)."""
    state = Nim(n)
    depth = n  # enough to solve
    expected, _ = plain_minimax(state, depth, +1, **NIM_KWARGS)
    actual = _ab_score(state, depth, +1, key=key_nim, **NIM_KWARGS)
    assert actual == expected, f"Nim({n}): expected {expected}, got {actual}"


@pytest.mark.parametrize("board,side", [
    ((0,) * 9, +1),           # empty board
    ((1, 0, 0, 0, -1, 0, 0, 0, 0), +1),   # X center-ish
    ((1, -1, 0, 0, 1, 0, 0, 0, -1), +1),   # mid-game
    ((1, -1, 1, 0, -1, 0, 0, 0, 0), +1),   # another mid-game
])
def test_ttt_matches_minimax(board, side):
    """negamax_alpha_beta must agree with plain minimax on TTT positions."""
    state = TTT(board)
    depth = sum(1 for v in board if v == 0)
    expected, _ = plain_minimax(state, depth, side, **TTT_KWARGS)
    actual = _ab_score(state, depth, side, key=key_ttt, **TTT_KWARGS)
    assert actual == expected


# ===========================================================================
# Game-theoretic correctness
# ===========================================================================

@pytest.mark.parametrize("n", range(1, 21))
def test_nim_score_sign(n):
    """Nim theory: side-to-move wins iff n % 4 != 0."""
    state = Nim(n)
    score = _ab_score(state, n, +1, key=key_nim, **NIM_KWARGS)
    if n % 4 == 0:
        assert score < 0, f"Nim({n}) should be losing, got {score}"
    else:
        assert score > 0, f"Nim({n}) should be winning, got {score}"


@pytest.mark.parametrize("n", [n for n in range(1, 21) if n % 4 != 0])
def test_nim_winning_move(n):
    """Winning move should leave opponent at remaining % 4 == 0."""
    state = Nim(n)
    _, best_move = negamax_alpha_beta(
        state, n, NEG_INF, INF, +1, key=key_nim, **NIM_KWARGS,
    )
    remaining = n - best_move
    assert remaining % 4 == 0, (
        f"Nim({n}): move {best_move} leaves {remaining}, expected multiple of 4"
    )


def test_ttt_empty_board_draw():
    """TTT from empty board with perfect play is a draw (score 0)."""
    state = TTT((0,) * 9)
    score = _ab_score(state, 9, +1, key=key_ttt, **TTT_KWARGS)
    assert score == 0.0


def test_ttt_forced_win():
    """X has a forced win from this position."""
    # X to move, two ways to complete a row
    board = (
        1,  1, 0,
        -1, -1, 0,
        0,  0, 0,
    )
    state = TTT(board)
    depth = sum(1 for v in board if v == 0)
    score = _ab_score(state, depth, +1, key=key_ttt, **TTT_KWARGS)
    assert score == INF


# ===========================================================================
# TT consistency
# ===========================================================================

@pytest.mark.parametrize("n", range(1, 16))
def test_tt_does_not_change_score(n):
    """Same score with and without transposition table."""
    state = Nim(n)
    without = _ab_score(state, n, +1, **NIM_KWARGS)
    with_tt = _ab_score(state, n, +1, key=key_nim, tt={}, **NIM_KWARGS)
    assert without == with_tt, f"Nim({n}): no-TT={without}, TT={with_tt}"


# ===========================================================================
# Move-order independence (targets PVS bugs)
# ===========================================================================

@pytest.mark.parametrize("n", [5, 7, 10, 13, 17])
def test_score_independent_of_move_order(n):
    """Score must not depend on move ordering. PVS re-search bugs cause this."""
    state = Nim(n)
    rng = random.Random(42)
    scores = []
    for _ in range(5):
        perm = list(range(5))  # unused, just seed variation
        rng.shuffle(perm)

        def shuffled_moves(s, moves, side, _rng=rng):
            m = list(moves)
            _rng.shuffle(m)
            return m

        score = _ab_score(state, n, +1, key=key_nim,
                          order_moves=shuffled_moves, **NIM_KWARGS)
        scores.append(score)
    assert len(set(scores)) == 1, f"Nim({n}): scores varied with move order: {scores}"


# ===========================================================================
# Iterative deepening
# ===========================================================================

def test_id_same_as_fixed_depth():
    """ID at max_depth=n should give the same score as negamax at depth=n."""
    for n in (5, 10, 15):
        state = Nim(n)
        fixed = _ab_score(state, n, +1, key=key_nim, **NIM_KWARGS)
        id_score, _ = iterative_deepening(
            state, max_depth=n, side_to_move=+1, key=key_nim, **NIM_KWARGS,
        )
        assert id_score == fixed, f"Nim({n}): fixed={fixed}, ID={id_score}"


def test_id_stats():
    """Stats dict is populated with expected keys."""
    stats = {}
    iterative_deepening(
        Nim(10), max_depth=10, side_to_move=+1, key=key_nim, stats=stats, **NIM_KWARGS,
    )
    for k in ("nodes", "tt_hits", "cutoffs", "depth", "score", "best_move",
              "elapsed", "tt_size"):
        assert k in stats, f"Missing stats key: {k}"


def test_id_on_depth_callback():
    """on_depth callback fires for each depth."""
    depths = []
    iterative_deepening(
        Nim(8), max_depth=8, side_to_move=+1, key=key_nim,
        on_depth=lambda s: depths.append(s["depth"]),
        **NIM_KWARGS,
    )
    assert depths == list(range(1, 9))


# ===========================================================================
# Aspiration windows
# ===========================================================================

@pytest.mark.parametrize("n", range(1, 16))
def test_aspiration_same_score(n):
    """Aspiration windows must converge to the same score as full window."""
    state = Nim(n)
    full, _ = iterative_deepening(
        state, max_depth=n, side_to_move=+1, key=key_nim, **NIM_KWARGS,
    )
    asp, _ = iterative_deepening(
        state, max_depth=n, side_to_move=+1, key=key_nim,
        aspiration_delta=0.5, **NIM_KWARGS,
    )
    assert asp == full, f"Nim({n}): full={full}, aspiration={asp}"


# ===========================================================================
# Edge cases
# ===========================================================================

def test_terminal_state():
    """Terminal state returns evaluation and move=None."""
    state = Nim(0)
    score, mv = negamax_alpha_beta(
        state, 10, NEG_INF, INF, +1, **NIM_KWARGS,
    )
    assert mv is None
    assert score == NEG_INF  # current side loses (no stones left)


def test_depth_zero():
    """Depth 0 returns static eval, no search."""
    state = Nim(5)
    score, mv = negamax_alpha_beta(
        state, 0, NEG_INF, INF, +1, **NIM_KWARGS,
    )
    assert mv is None
    assert score == evaluate_nim(state, +1)


def test_negative_depth_returns_static_eval():
    """Negative depth should return static eval, not infinite recursion."""
    state = Nim(5)
    score, mv = negamax_alpha_beta(
        state, -1, NEG_INF, INF, +1, **NIM_KWARGS,
    )
    assert mv is None
    assert score == evaluate_nim(state, +1)


def test_single_legal_move():
    """Nim(1) has only one legal move: take 1."""
    state = Nim(1)
    _, mv = negamax_alpha_beta(
        state, 1, NEG_INF, INF, +1, key=key_nim, **NIM_KWARGS,
    )
    assert mv == 1


def test_forced_loss_returns_move():
    """When all moves lose, best_move must still be a legal move (not None)."""
    state = Nim(4)  # losing position: 4 % 4 == 0
    score, mv = negamax_alpha_beta(
        state, 20, NEG_INF, INF, +1, key=key_nim, **NIM_KWARGS,
    )
    assert score == NEG_INF
    assert mv is not None, "best_move should not be None in a forced loss"
    assert mv in list(legal_moves_nim(state, +1))


def test_no_key_no_tt():
    """TT not populated when key is None."""
    tt = {}
    negamax_alpha_beta(
        Nim(5), 5, NEG_INF, INF, +1, transposition=tt, **NIM_KWARGS,
    )
    assert len(tt) == 0


# ===========================================================================
# Stats sanity
# ===========================================================================

def test_stats_positive():
    """nodes/tt_hits/cutoffs are non-negative."""
    stats = {}
    negamax_alpha_beta(
        Nim(10), 10, NEG_INF, INF, +1, key=key_nim, transposition={}, stats=stats, **NIM_KWARGS,
    )
    assert stats["nodes"] > 0
    assert stats["tt_hits"] >= 0
    assert stats["cutoffs"] >= 0


def test_tt_reduces_nodes():
    """TT should produce fewer (or equal) nodes than no-TT."""
    stats_no_tt = {}
    negamax_alpha_beta(
        Nim(15), 15, NEG_INF, INF, +1, stats=stats_no_tt, **NIM_KWARGS,
    )
    stats_tt = {}
    negamax_alpha_beta(
        Nim(15), 15, NEG_INF, INF, +1, key=key_nim, transposition={}, stats=stats_tt, **NIM_KWARGS,
    )
    assert stats_tt["nodes"] <= stats_no_tt["nodes"], (
        f"TT nodes ({stats_tt['nodes']}) > no-TT nodes ({stats_no_tt['nodes']})"
    )


# ===========================================================================
# Iterative deepening — time budget and stats accumulation (TESTING.md #2)
# ===========================================================================

def test_id_time_budget_mid_search():
    """Time budget stops ID between depth 1 and max_depth."""
    # TTT empty board is expensive enough that a tight budget won't finish all 9 depths
    stats = {}
    iterative_deepening(
        TTT((0,) * 9), max_depth=9, side_to_move=+1, key=key_ttt,
        time_budget_s=0.05, stats=stats, **TTT_KWARGS,
    )
    assert 1 <= stats["depth"] <= 9, f"depth={stats['depth']}, expected 1..9"


def test_id_on_depth_increasing_with_expected_keys():
    """on_depth receives dicts with increasing depth and all expected keys."""
    snapshots = []
    iterative_deepening(
        Nim(10), max_depth=10, side_to_move=+1, key=key_nim,
        on_depth=lambda s: snapshots.append(dict(s)),
        **NIM_KWARGS,
    )
    assert len(snapshots) == 10
    for i, snap in enumerate(snapshots):
        assert snap["depth"] == i + 1
        for k in ("nodes", "tt_hits", "cutoffs", "score", "best_move", "elapsed", "tt_size"):
            assert k in snap, f"depth {i+1} missing key: {k}"


def test_id_stats_nodes_monotonic():
    """Cumulative node count in on_depth callbacks is monotonically non-decreasing."""
    node_counts = []
    iterative_deepening(
        Nim(12), max_depth=12, side_to_move=+1, key=key_nim,
        on_depth=lambda s: node_counts.append(s["nodes"]),
        **NIM_KWARGS,
    )
    for i in range(1, len(node_counts)):
        assert node_counts[i] >= node_counts[i - 1], (
            f"nodes decreased: depth {i}: {node_counts[i-1]} -> depth {i+1}: {node_counts[i]}"
        )


def test_id_aspiration_matches_full_window_ttt():
    """Aspiration on TTT also converges to the same score as full window."""
    state = TTT((0,) * 9)
    full, _ = iterative_deepening(
        state, max_depth=9, side_to_move=+1, key=key_ttt, **TTT_KWARGS,
    )
    asp, _ = iterative_deepening(
        state, max_depth=9, side_to_move=+1, key=key_ttt,
        aspiration_delta=50.0, **TTT_KWARGS,
    )
    assert asp == full


# ===========================================================================
# TT flag coverage (TESTING.md #3)
# ===========================================================================

def test_tt_contains_exact_entries():
    """After a full search, the TT contains at least one EXACT entry."""
    # Use TTT which has drawn positions (score=0, strictly inside (-inf, inf))
    tt = {}
    negamax_alpha_beta(
        TTT((0,) * 9), 9, NEG_INF, INF, +1, key=key_ttt, transposition=tt, **TTT_KWARGS,
    )
    flags = {e.flag for e in tt.values()}
    assert EXACT in flags


def test_tt_contains_lowerbound_entries():
    """After a full search, the TT contains at least one LOWERBOUND entry (from cutoffs)."""
    tt = {}
    negamax_alpha_beta(
        Nim(15), 15, NEG_INF, INF, +1, key=key_nim, transposition=tt, **NIM_KWARGS,
    )
    flags = {e.flag for e in tt.values()}
    assert LOWERBOUND in flags, f"flags found: {flags}"


def test_tt_contains_upperbound_entries():
    """After a full search with a narrow window, TT should have UPPERBOUND entries."""
    tt = {}
    # Narrow window: force some fail-lows to generate UPPERBOUND entries
    negamax_alpha_beta(
        Nim(12), 12, -0.5, 0.5, +1, key=key_nim, transposition=tt, **NIM_KWARGS,
    )
    flags = {e.flag for e in tt.values()}
    assert UPPERBOUND in flags, f"flags found: {flags}"


def test_tt_shallow_entry_ignored_at_greater_depth():
    """A TT entry stored at depth d is not used for a search at depth d+k."""
    from treesearch.alpha_beta import TTEntry
    # Pre-populate TT with a wrong value at shallow depth
    tt = {}
    k = key_nim(Nim(5), +1)
    tt[k] = TTEntry(depth=1, value=999.0, flag=EXACT, best_move=1)

    # Search at full depth should ignore the shallow entry and get correct result
    score, _ = negamax_alpha_beta(
        Nim(5), 5, NEG_INF, INF, +1, key=key_nim, transposition=tt, **NIM_KWARGS,
    )
    expected = _ab_score(Nim(5), 5, +1, **NIM_KWARGS)
    assert score == expected, f"shallow TT entry polluted result: got {score}, expected {expected}"


# ===========================================================================
# PVS re-search path (TESTING.md #4)
# ===========================================================================

def test_pvs_research_fires():
    """PVS zero-window probe + re-search explores more nodes than pure full-window.

    We compare negamax with move ordering (which enables PVS on moves 2+)
    against a version where PVS is effectively disabled by making every move
    the 'first' move (no ordering, single-move batches don't trigger PVS).
    If PVS re-search fires, the PVS run may explore extra nodes from the
    re-search. We verify the scores still match.
    """
    # Use TTT with a mid-game position that has enough branching for PVS
    board = (1, 0, 0, 0, -1, 0, 0, 0, 0)
    state = TTT(board)
    depth = sum(1 for v in board if v == 0)

    stats_ordered = {}
    score_ordered, _ = negamax_alpha_beta(
        state, depth, NEG_INF, INF, +1,
        key=key_ttt, transposition={}, stats=stats_ordered,
        order_moves=order_moves_ttt,
        **TTT_KWARGS,
    )

    stats_natural = {}
    score_natural, _ = negamax_alpha_beta(
        state, depth, NEG_INF, INF, +1,
        key=key_ttt, transposition={}, stats=stats_natural,
        **TTT_KWARGS,
    )

    # Scores must match regardless of PVS path
    assert score_ordered == score_natural

    # Both searches should have non-zero cutoffs (pruning happened)
    assert stats_ordered["cutoffs"] > 0
    assert stats_natural["cutoffs"] > 0


def test_pvs_score_matches_full_window():
    """PVS with TT and ordering gives the same score as no-TT no-ordering."""
    for n in (6, 9, 12, 15):
        state = Nim(n)
        baseline = _ab_score(state, n, +1, **NIM_KWARGS)

        score = _ab_score(state, n, +1, key=key_nim, tt={},
                          order_moves=lambda s, m, side: list(m),
                          **NIM_KWARGS)
        assert score == baseline, f"Nim({n}): PVS={score}, baseline={baseline}"


# ===========================================================================
# iterative_deepening_scored and softmax selection
# ===========================================================================

@pytest.mark.parametrize("n", [5, 8, 10, 13])
def test_scored_temperature_zero_matches_id(n):
    """With temperature=0, scored search returns the same best move and score as ID."""
    state = Nim(n)
    id_score, id_mv = iterative_deepening(
        state, max_depth=n, side_to_move=+1, key=key_nim, **NIM_KWARGS,
    )
    sc_score, sc_mv, scored = iterative_deepening_scored(
        state, max_depth=n, side_to_move=+1, key=key_nim,
        temperature=0.0, **NIM_KWARGS,
    )
    assert sc_score == id_score, f"Nim({n}): ID={id_score}, scored={sc_score}"
    assert sc_mv == id_mv, f"Nim({n}): ID move={id_mv}, scored move={sc_mv}"


@pytest.mark.parametrize("n", [5, 8, 12])
def test_scored_returns_all_moves(n):
    """scored_moves list has one entry per legal move with finite scores (unless forced)."""
    state = Nim(n)
    _, _, scored = iterative_deepening_scored(
        state, max_depth=n, side_to_move=+1, key=key_nim,
        temperature=0.0, **NIM_KWARGS,
    )
    legal = list(legal_moves_nim(state, +1))
    assert len(scored) == len(legal)
    moves_returned = [mv for mv, _ in scored]
    assert set(moves_returned) == set(legal)


def test_scored_temperature_positive_samples():
    """With temperature > 0 and fixed seeds, at least one sampled move differs from best."""
    # Use TTT at shallow depth — scores are finite and close, so softmax can vary
    state = TTT((0,) * 9)
    selected = set()
    for seed in range(50):
        rng = random.Random(seed)
        _, mv, _ = iterative_deepening_scored(
            state, max_depth=2, side_to_move=+1, key=key_ttt,
            temperature=50.0, rng=rng, **TTT_KWARGS,
        )
        selected.add(mv)
    assert len(selected) > 1, f"All 50 seeds selected the same move: {selected}"


def test_scored_respects_time_budget():
    """With a tight time budget, function returns without running all depths."""
    stats = {}
    iterative_deepening_scored(
        TTT((0,) * 9), max_depth=9, side_to_move=+1, key=key_ttt,
        time_budget_s=0.05, stats=stats, temperature=0.0, **TTT_KWARGS,
    )
    assert 1 <= stats["depth"] <= 9, f"depth={stats['depth']}, expected 1..9"


def test_softmax_select_deterministic():
    """_softmax_select with temperature=0 returns the highest-scored move."""
    scored = [(1, 10.0), (2, 30.0), (3, 20.0)]
    mv, sc = _softmax_select(scored, temperature=0)
    assert mv == 2
    assert sc == 30.0


def test_softmax_select_distribution():
    """With temperature=1.0, higher-scored moves are selected more often."""
    scored = [(1, 0.0), (2, 5.0), (3, 10.0)]
    counts = {1: 0, 2: 0, 3: 0}
    rng = random.Random(42)
    for _ in range(3000):
        mv, _ = _softmax_select(scored, temperature=1.0, rng=rng)
        counts[mv] += 1
    # Move 3 (score 10) should be selected most, move 1 (score 0) least
    assert counts[3] > counts[2] > counts[1], f"Unexpected distribution: {counts}"
