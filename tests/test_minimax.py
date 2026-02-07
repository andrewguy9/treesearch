"""Standalone tests for plain_minimax correctness."""

import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "examples"))

from treesearch import plain_minimax
from nim import Nim, legal_moves_nim, apply_move_nim, is_terminal_nim, evaluate_nim
from tictactoe import (
    TTT, legal_moves_ttt, apply_move_ttt, is_terminal_ttt, evaluate_ttt,
)

NIM_KW = dict(
    legal_moves=legal_moves_nim,
    apply_move=apply_move_nim,
    is_terminal=is_terminal_nim,
    evaluate=evaluate_nim,
)

TTT_KW = dict(
    legal_moves=legal_moves_ttt,
    apply_move=apply_move_ttt,
    is_terminal=is_terminal_ttt,
    evaluate=evaluate_ttt,
)


# ---------------------------------------------------------------------------
# Known game-theoretic values
# ---------------------------------------------------------------------------

class TestNimKnownValues:
    """In subtraction game Nim (take 1-3), n%4==0 is a loss for the mover."""

    @pytest.mark.parametrize("n", [4, 8, 12, 16, 20])
    def test_losing_positions(self, n):
        score, _ = plain_minimax(Nim(n), n, +1, **NIM_KW)
        assert score < 0, f"Nim({n}) should be losing for mover"

    @pytest.mark.parametrize("n", [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15])
    def test_winning_positions(self, n):
        score, _ = plain_minimax(Nim(n), n, +1, **NIM_KW)
        assert score > 0, f"Nim({n}) should be winning for mover"

    @pytest.mark.parametrize("n", [1, 2, 3, 5, 6, 7])
    def test_winning_move_leaves_multiple_of_4(self, n):
        """The optimal move from a winning position leaves n%4==0 stones."""
        _, move = plain_minimax(Nim(n), n, +1, **NIM_KW)
        remaining = n - move
        assert remaining % 4 == 0, f"Nim({n}): move {move} leaves {remaining}"


class TestTTTKnownValues:

    def test_empty_board_is_draw(self):
        score, _ = plain_minimax(TTT((0,) * 9), 9, +1, **TTT_KW)
        assert score == 0

    def test_one_move_from_x_win(self):
        # X has top row nearly complete: X X _  /  O O _  /  _ _ _
        board = (1, 1, 0, -1, -1, 0, 0, 0, 0)
        score, move = plain_minimax(TTT(board), 5, +1, **TTT_KW)
        assert score > 0
        assert move == 2  # complete the top row


# ---------------------------------------------------------------------------
# Terminal and leaf behavior
# ---------------------------------------------------------------------------

class TestTerminalAndLeaf:

    def test_terminal_returns_eval_and_no_move(self):
        """At a terminal state (even with depth > 0), return eval and move=None."""
        score, move = plain_minimax(Nim(0), 10, +1, **NIM_KW)
        assert move is None
        # Nim(0) is terminal: current side has no stones to take → loses
        assert score < 0

    def test_depth_zero_returns_eval_and_no_move(self):
        """At depth 0 on a non-terminal state, return static eval and move=None."""
        score, move = plain_minimax(Nim(5), 0, +1, **NIM_KW)
        assert move is None
        assert isinstance(score, float)

    def test_no_legal_moves_at_nonterminal(self):
        """If legal_moves returns nothing at a non-terminal, returns -inf (no moves = loss)."""
        score, move = plain_minimax(
            "stuck", 5, +1,
            legal_moves=lambda s, side: [],
            apply_move=lambda s, m, side: s,
            is_terminal=lambda s: False,
            evaluate=lambda s, side: 42.0,
        )
        # best_value never updated from -inf since the loop body never runs
        assert score == float("-inf")
        assert move is None


# ---------------------------------------------------------------------------
# Single legal move
# ---------------------------------------------------------------------------

class TestSingleMove:

    def test_single_move_returned(self):
        """With exactly one legal move, that move is returned."""
        # Nim(1): only legal move is take 1
        _, move = plain_minimax(Nim(1), 1, +1, **NIM_KW)
        assert move == 1


# ---------------------------------------------------------------------------
# Side-to-move sign flip
# ---------------------------------------------------------------------------

class TestSignFlip:

    @pytest.mark.parametrize("board", [
        (0,) * 9,                              # empty — symmetric, either side can go first
        (1, 0, 0, 0, -1, 0, 0, 0, 0),         # equal pieces — valid for either side
    ])
    def test_opposite_side_negated_score(self, board):
        """Same position, opposite side_to_move → negated score (TTT eval is side-aware)."""
        depth = sum(1 for v in board if v == 0)
        score_plus, _ = plain_minimax(TTT(board), depth, +1, **TTT_KW)
        score_minus, _ = plain_minimax(TTT(board), depth, -1, **TTT_KW)
        assert score_plus == -score_minus, f"board={board}: +1={score_plus}, -1={score_minus}"


# ---------------------------------------------------------------------------
# Best move verification
# ---------------------------------------------------------------------------

class TestBestMoveIsActuallyBest:

    @pytest.mark.parametrize("n", [2, 3, 5, 6, 7, 9, 10])
    def test_returned_move_achieves_returned_score(self, n):
        """The move returned by minimax achieves the reported score."""
        score, best_move = plain_minimax(Nim(n), n, +1, **NIM_KW)
        assert best_move is not None
        child = apply_move_nim(Nim(n), best_move, +1)
        child_score, _ = plain_minimax(child, n - 1, -1, **NIM_KW)
        # Negamax: parent score = -child_score
        assert score == -child_score

    @pytest.mark.parametrize("n", [2, 3, 5, 6, 7])
    def test_no_move_beats_best(self, n):
        """No alternative move produces a higher score than the best."""
        score, _ = plain_minimax(Nim(n), n, +1, **NIM_KW)
        for mv in legal_moves_nim(Nim(n), +1):
            child = apply_move_nim(Nim(n), mv, +1)
            child_score, _ = plain_minimax(child, n - 1, -1, **NIM_KW)
            assert -child_score <= score, f"Nim({n}): move {mv} gives {-child_score} > {score}"
