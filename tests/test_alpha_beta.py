"""Tests for negamax_alpha_beta and iterative_deepening correctness."""

import random
import sys
import os

import pytest

# Allow importing examples as modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "examples"))

from treesearch import plain_minimax, negamax_alpha_beta, iterative_deepening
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


def test_single_legal_move():
    """Nim(1) has only one legal move: take 1."""
    state = Nim(1)
    _, mv = negamax_alpha_beta(
        state, 1, NEG_INF, INF, +1, key=key_nim, **NIM_KWARGS,
    )
    assert mv == 1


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
