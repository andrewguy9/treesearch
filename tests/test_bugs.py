"""Demonstrations of known bugs documented in BUGS.md.

Each test is marked with xfail (the bug exists today) so the suite stays
green.  When a bug is fixed, its xfail will start passing and pytest will
report it as XPASS — remove the marker at that point.
"""

import sys
import os
import subprocess

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "examples"))

from treesearch import astar, ida_star, dfbnb, iterative_deepening
from treesearch.alpha_beta import TTEntry


# ---------------------------------------------------------------------------
# Bug #1: A* missing stale-entry skip
# ---------------------------------------------------------------------------

class TestBug1AstarStaleEntry:

    @pytest.mark.xfail(reason="Bug #1: A* lacks stale-entry skip after heappop — wastes expansions")
    def test_astar_does_not_expand_stale_entries(self):
        """A node whose g-score was improved should not have legal_moves
        called from the stale heap entry.  Without the skip, node B gets
        its legal_moves called twice.

        The trick is making the stale entry pop *before* the fresh one.
        We use heuristics: B first reached via 0->B with g=3, h=0, f=3.
        Then B is reached via 0->A->B with g=2, h=0, f=2.  The f=2 entry
        pops first (correct), then f=3 pops (stale — should be skipped).
        """
        #   0 --3--> B --1--> goal
        #   0 --1--> A --1--> B --1--> goal
        # Optimal: 0->A->B->goal, cost=3
        # Node B pushed twice: g=3 (from 0->B), then g=2 (from 0->A->B)
        # After B is expanded at g=2, the g=3 entry is stale.
        edges = {
            0: [("B", 3.0), ("A", 1.0)],
            "A": [("B", 1.0)],
            "B": [("goal", 1.0)],
            "goal": [],
        }
        legal_calls = {}

        def counting_legal(s):
            legal_calls[s] = legal_calls.get(s, 0) + 1
            return [dst for dst, _ in edges[s]]

        cost, _, _ = astar(
            0, lambda s: s == "goal",
            counting_legal, lambda s, m: m,
            move_cost=lambda s, m: next(c for dst, c in edges[s] if dst == m),
            heuristic=lambda s: 0.0,
        )
        assert cost == 3.0  # result is correct despite the bug
        # Bug: legal_moves called twice for B (stale g=3 entry + fresh g=2 entry)
        assert legal_calls.get("B", 0) == 1, (
            f"legal_moves called {legal_calls['B']} times for node B, expected 1"
        )


# ---------------------------------------------------------------------------
# Bug #3: Mutable List inside frozen dataclass
# ---------------------------------------------------------------------------

class TestBug3MutableListInFrozenDataclass:

    @pytest.mark.xfail(reason="Bug #3: Purse.coins is a mutable List inside frozen=True dataclass")
    def test_frozen_purse_coins_not_mutatable(self):
        """A frozen dataclass should not allow mutation of its fields."""
        from coins import Purse
        p = Purse(coins=[1, 5, 10])
        original_sum = sum(p.coins)

        # This should raise, but doesn't because List is mutable
        with pytest.raises(AttributeError):
            p.coins.append(25)

        # If we get here, the mutation succeeded (bug)
        assert sum(p.coins) == original_sum, (
            f"Purse.coins was mutated: {p.coins}, sum changed from {original_sum} to {sum(p.coins)}"
        )


# ---------------------------------------------------------------------------
# Bug #4: Dead fallback code in iterative_deepening
# ---------------------------------------------------------------------------

class TestBug4DeadFallbackCode:

    @pytest.mark.xfail(reason="Bug #4: max_depth=0 hits dead fallback instead of raising ValueError")
    def test_max_depth_zero_raises(self):
        """max_depth=0 should raise ValueError, not silently fall through to
        the dead-code fallback that does a depth=1 search."""
        from nim import (Nim, legal_moves_nim, apply_move_nim,
                         is_terminal_nim, evaluate_nim, key_nim)

        with pytest.raises(ValueError, match="max_depth"):
            iterative_deepening(
                Nim(5), max_depth=0, side_to_move=+1,
                legal_moves=legal_moves_nim,
                apply_move=apply_move_nim,
                is_terminal=is_terminal_nim,
                evaluate=evaluate_nim,
                key=key_nim,
            )


# ---------------------------------------------------------------------------
# Bug #5: Bare TimeoutError catch
# ---------------------------------------------------------------------------

class TestBug5BareTimeoutErrorCatch:

    @pytest.mark.xfail(reason="Bug #5: ida_star swallows user TimeoutError from callbacks")
    def test_ida_star_does_not_swallow_user_timeout(self):
        """A TimeoutError raised by a user callback should propagate, not be
        caught as a time-budget timeout."""
        def exploding_legal_moves(s):
            raise TimeoutError("unrelated user error")

        # Should propagate TimeoutError, not return ("TIME", ...)
        with pytest.raises(TimeoutError, match="unrelated"):
            ida_star(
                0, lambda s: s == 10,
                exploding_legal_moves, lambda s, m: s + m,
                move_cost=lambda s, m: 1.0,
                heuristic=lambda s: 0.0,
            )

    @pytest.mark.xfail(reason="Bug #5: dfbnb swallows user TimeoutError from callbacks")
    def test_dfbnb_does_not_swallow_user_timeout(self):
        """Same issue in dfbnb."""
        def exploding_legal_moves(s):
            raise TimeoutError("unrelated user error")

        with pytest.raises(TimeoutError, match="unrelated"):
            dfbnb(
                0, lambda s: s == 10,
                exploding_legal_moves, lambda s, m: s + m,
                move_cost=lambda s, m: 1.0,
                heuristic=lambda s: 0.0,
            )


# ---------------------------------------------------------------------------
# Bug #8: nim.py runs at import time
# ---------------------------------------------------------------------------

class TestBug8NimImportSideEffect:

    def test_importing_nim_produces_no_output(self):
        """Importing examples/nim.py should not produce any output.
        (Bug #8 was already fixed — code is behind if __name__ == '__main__'.)"""
        result = subprocess.run(
            [sys.executable, "-c", "import nim"],
            capture_output=True, text=True,
            cwd=os.path.join(os.path.dirname(__file__), os.pardir, "examples"),
        )
        assert result.stdout == "", f"Import produced output: {result.stdout!r}"
