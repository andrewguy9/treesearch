"""Test suite for search algorithms: astar, ida_star, dfbnb, dijkstra."""

import pytest
from math import ceil
from treesearch import astar, ida_star, dfbnb, dijkstra, OK, TIME, NOSOLUTION, LIMIT


# ---------------------------------------------------------------------------
# Coin-change helpers (reused across several tests)
# ---------------------------------------------------------------------------

COINS = (1, 5, 10, 25)


def _coin_legal(amt, goal, coins=COINS):
    return (c for c in coins if amt + c <= goal)


def _coin_apply(amt, mv):
    return amt + mv


def _coin_heuristic(amt, goal, coins=COINS):
    if amt >= goal:
        return 0.0
    return float(ceil((goal - amt) / max(coins)))


def _coin_move_cost(amt, mv):
    return 1.0


# ---------------------------------------------------------------------------
# Grid pathfinding helpers
# ---------------------------------------------------------------------------

def _make_grid(walls, width, height):
    """Return (legal_moves, apply_move) for a 2D grid with blocked cells."""
    wall_set = set(walls)
    directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]

    def legal_moves(pos):
        r, c = pos
        moves = []
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width and (nr, nc) not in wall_set:
                moves.append((dr, dc))
        return moves

    def apply_move(pos, mv):
        return (pos[0] + mv[0], pos[1] + mv[1])

    return legal_moves, apply_move


# ---------------------------------------------------------------------------
# Small graph helper (shared by weighted-edge tests)
# ---------------------------------------------------------------------------

GRAPH_ABD = {
    "A": [("B", 1.0), ("D", 10.0)],
    "B": [("D", 1.0)],
    "D": [],
}


def _graph_legal(graph):
    return lambda s: [dst for dst, _ in graph[s]]


def _graph_apply(s, m):
    return m


def _graph_cost(graph):
    return lambda s, m: next(c for dst, c in graph[s] if dst == m)


# ===========================================================================
#  A* tests
# ===========================================================================

class TestAstarOracle:

    @pytest.mark.parametrize("goal", [1, 5, 10, 15, 25, 30, 63, 99])
    def test_coin_change_matches_dijkstra(self, goal):
        legal = lambda amt: _coin_legal(amt, goal)
        heuristic = lambda amt: _coin_heuristic(amt, goal)
        is_goal = lambda amt: amt == goal

        a_status, a_result = astar(
            0, is_goal, legal, _coin_apply,
            heuristic=heuristic, key=lambda amt: amt,
        )
        d_status, d_result = dijkstra(
            0, is_goal, legal, _coin_apply,
            key=lambda amt: amt,
        )
        assert a_status == OK
        assert d_status == OK
        astar_cost, _, astar_moves = a_result
        dijkstra_cost, _, dijkstra_moves = d_result
        assert astar_cost == dijkstra_cost
        assert len(astar_moves) == len(dijkstra_moves)

    def test_grid_matches_dijkstra(self):
        walls = [(1, 1), (1, 2), (1, 3), (3, 3), (3, 4), (3, 5)]
        legal_moves, apply_move = _make_grid(walls, width=7, height=5)

        cases = [
            ((0, 0), (4, 6)),
            ((0, 0), (2, 4)),
            ((4, 0), (0, 6)),
            ((2, 0), (2, 6)),
        ]

        def manhattan(goal):
            return lambda pos: abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

        for start, goal in cases:
            is_goal = lambda s, g=goal: s == g

            a_status, a_result = astar(
                start, is_goal, legal_moves, apply_move,
                heuristic=manhattan(goal),
            )
            d_status, d_result = dijkstra(
                start, is_goal, legal_moves, apply_move,
            )
            assert a_status == OK
            assert d_status == OK
            assert a_result[0] == d_result[0], f"{start}->{goal}"


class TestAstarKnownSolutions:

    def test_coin_change_63(self):
        goal = 63
        status, result = astar(
            0, lambda amt: amt == goal,
            lambda amt: _coin_legal(amt, goal), _coin_apply,
            heuristic=lambda amt: _coin_heuristic(amt, goal),
            key=lambda amt: amt,
        )
        assert status == OK
        assert result[0] == 6

    def test_coin_change_30(self):
        goal = 30
        status, result = astar(
            0, lambda amt: amt == goal,
            lambda amt: _coin_legal(amt, goal), _coin_apply,
            heuristic=lambda amt: _coin_heuristic(amt, goal),
            key=lambda amt: amt,
        )
        assert status == OK
        assert result[0] == 2

    def test_trivial_goal_zero_cost(self):
        status, result = astar(
            42, lambda s: s == 42,
            lambda s: [], lambda s, m: s,
        )
        assert status == OK
        cost, states, moves = result
        assert cost == 0
        assert states == [42]
        assert moves == []

    def test_single_step(self):
        status, result = astar(
            0, lambda s: s == 5,
            lambda s: [5] if s == 0 else [],
            lambda s, m: m,
            move_cost=lambda s, m: 3.0,
        )
        assert status == OK
        cost, states, moves = result
        assert cost == 3.0
        assert states == [0, 5]
        assert moves == [5]


class TestAstarHeuristic:

    def test_zero_heuristic_same_as_dijkstra(self):
        goal = 63
        legal = lambda amt: _coin_legal(amt, goal)
        is_goal = lambda amt: amt == goal

        a_status, a_result = astar(
            0, is_goal, legal, _coin_apply,
            heuristic=lambda s: 0.0,
            key=lambda amt: amt,
        )
        d_status, d_result = dijkstra(
            0, is_goal, legal, _coin_apply,
            key=lambda amt: amt,
        )
        assert a_status == OK
        assert d_status == OK
        assert a_result[0] == d_result[0]
        assert len(a_result[1]) == len(d_result[1])

    def test_heuristic_reduces_expansions(self):
        goal = 99
        is_goal = lambda amt: amt == goal
        expansion_count = [0]

        def counting_legal(use_counter):
            def wrapper(amt):
                if use_counter:
                    expansion_count[0] += 1
                return _coin_legal(amt, goal)
            return wrapper

        expansion_count[0] = 0
        astar(
            0, is_goal, counting_legal(True), _coin_apply,
            heuristic=lambda amt: _coin_heuristic(amt, goal),
            key=lambda amt: amt,
        )
        expansions_with_h = expansion_count[0]

        expansion_count[0] = 0
        astar(
            0, is_goal, counting_legal(True), _coin_apply,
            heuristic=lambda s: 0.0,
            key=lambda amt: amt,
        )
        expansions_without_h = expansion_count[0]

        assert expansions_with_h < expansions_without_h


class TestAstarEdgeCases:

    def test_no_solution(self):
        status, result = astar(0, lambda s: s == 100, lambda s: [], lambda s, m: s)
        assert status == NOSOLUTION
        assert result is None

    def test_max_expansions(self):
        status, result = astar(0, lambda s: s == 1000, lambda s: [1], lambda s, m: s + m,
              max_expansions=5)
        assert status == LIMIT
        assert result is None

    def test_max_expansions_exact_count(self):
        """max_expansions=N expands exactly N nodes (not N+1)."""
        expansion_count = [0]

        def counting_legal(s):
            expansion_count[0] += 1
            return [1] if s < 1000 else []

        for n in (1, 3, 5, 10):
            expansion_count[0] = 0
            astar(0, lambda s: s == 1000, counting_legal, lambda s, m: s + m,
                  max_expansions=n)
            assert expansion_count[0] == n, (
                f"max_expansions={n}: expanded {expansion_count[0]} nodes"
            )

    def test_start_is_goal(self):
        status, result = astar(
            "done", lambda s: s == "done",
            lambda s: ["a", "b"], lambda s, m: m,
        )
        assert status == OK
        cost, states, moves = result
        assert cost == 0
        assert states == ["done"]
        assert moves == []

    def test_path_reconstruction(self):
        """Applying returned moves in sequence reproduces the returned states."""
        goal = 30
        status, result = astar(
            0, lambda amt: amt == goal,
            lambda amt: _coin_legal(amt, goal), _coin_apply,
            heuristic=lambda amt: _coin_heuristic(amt, goal),
            key=lambda amt: amt,
        )
        assert status == OK
        cost, states, moves = result
        assert len(states) == len(moves) + 1
        for i, mv in enumerate(moves):
            assert _coin_apply(states[i], mv) == states[i + 1]

    def test_key_deduplication(self):
        """Two distinct state objects with the same key are treated as one node."""
        start = (0, "a")
        status, result = astar(
            start,
            lambda s: s[0] == 2,
            lambda s: [1],
            lambda s, m: (s[0] + m, "x"),
            key=lambda s: s[0],
        )
        assert status == OK
        cost, states, moves = result
        assert cost == 2
        assert len(states) == 3


class TestAstarWeighted:

    def test_weighted_avoids_expensive_path(self):
        status, result = astar(
            "A", lambda s: s == "D",
            _graph_legal(GRAPH_ABD), _graph_apply,
            move_cost=_graph_cost(GRAPH_ABD),
        )
        assert status == OK
        cost, states, _ = result
        assert cost == 2.0
        assert states == ["A", "B", "D"]

    def test_weighted_detour(self):
        edges = {0: [(1, 1.0), (3, 2.0)], 1: [(2, 100.0)], 3: [(2, 2.0)], 2: []}
        status, result = astar(
            0, lambda s: s == 2,
            _graph_legal(edges), _graph_apply,
            move_cost=_graph_cost(edges),
        )
        assert status == OK
        cost, states, _ = result
        assert cost == 4.0
        assert states == [0, 3, 2]


# ===========================================================================
#  IDA* tests
# ===========================================================================

class TestIdaStarOracle:

    @pytest.mark.parametrize("goal", [1, 5, 10, 15, 25, 30, 63])
    def test_coin_change_matches_dijkstra(self, goal):
        legal = lambda amt: _coin_legal(amt, goal)
        heuristic = lambda amt: _coin_heuristic(amt, goal)
        is_goal = lambda amt: amt == goal

        status, result = ida_star(
            0, is_goal, legal, _coin_apply,
            move_cost=_coin_move_cost, heuristic=heuristic,
        )
        d_status, d_result = dijkstra(
            0, is_goal, legal, _coin_apply,
            key=lambda amt: amt,
        )
        assert status == OK
        assert d_status == OK
        ida_cost, _, _ = result
        assert ida_cost == d_result[0]

    def test_grid_matches_dijkstra(self):
        walls = [(1, 1), (1, 2), (1, 3), (3, 3), (3, 4), (3, 5)]
        legal_moves, apply_move = _make_grid(walls, width=7, height=5)

        cases = [((0, 0), (4, 6)), ((0, 0), (2, 4)), ((2, 0), (2, 6))]

        def manhattan(goal):
            return lambda pos: abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

        for start, goal in cases:
            is_goal = lambda s, g=goal: s == g
            status, result = ida_star(
                start, is_goal, legal_moves, apply_move,
                move_cost=lambda s, m: 1.0, heuristic=manhattan(goal),
            )
            d_status, d_result = dijkstra(
                start, is_goal, legal_moves, apply_move,
            )
            assert status == OK, f"{start}->{goal}"
            assert d_status == OK, f"{start}->{goal}"
            assert result[0] == d_result[0], f"{start}->{goal}"


class TestIdaStarKnownSolutions:

    def test_coin_change_63(self):
        goal = 63
        status, result = ida_star(
            0, lambda amt: amt == goal,
            lambda amt: _coin_legal(amt, goal), _coin_apply,
            move_cost=_coin_move_cost,
            heuristic=lambda amt: _coin_heuristic(amt, goal),
        )
        assert status == OK
        assert result[0] == 6

    def test_coin_change_30(self):
        goal = 30
        status, result = ida_star(
            0, lambda amt: amt == goal,
            lambda amt: _coin_legal(amt, goal), _coin_apply,
            move_cost=_coin_move_cost,
            heuristic=lambda amt: _coin_heuristic(amt, goal),
        )
        assert status == OK
        assert result[0] == 2

    def test_single_step(self):
        status, result = ida_star(
            0, lambda s: s == 5,
            lambda s: [5] if s == 0 else [],
            lambda s, m: m,
            move_cost=lambda s, m: 3.0,
            heuristic=lambda s: 0.0,
        )
        assert status == OK
        cost, states, moves = result
        assert cost == 3.0
        assert states == [0, 5]
        assert moves == [5]


class TestIdaStarEdgeCases:

    def test_no_solution(self):
        status, result = ida_star(
            0, lambda s: s == 100,
            lambda s: [],
            lambda s, m: s,
            move_cost=lambda s, m: 1.0,
            heuristic=lambda s: 0.0,
        )
        assert status == NOSOLUTION
        assert result is None

    def test_start_is_goal(self):
        status, result = ida_star(
            42, lambda s: s == 42,
            lambda s: [1, 2],
            lambda s, m: s + m,
            move_cost=lambda s, m: 1.0,
            heuristic=lambda s: 0.0,
        )
        assert status == OK
        cost, states, moves = result
        assert cost == 0
        assert states == [42]
        assert moves == []

    def test_time_budget_returns_time(self):
        """With a tiny time budget on a large problem, IDA* returns TIME."""
        goal = 9999
        status, _ = ida_star(
            0, lambda s: s == goal,
            lambda s: [1] if s < goal else [],
            lambda s, m: s + m,
            move_cost=lambda s, m: 1.0,
            heuristic=lambda s: 0.0,
            time_budget_s=0.0,  # instant timeout
        )
        assert status == TIME

    def test_path_reconstruction(self):
        goal = 15
        status, result = ida_star(
            0, lambda amt: amt == goal,
            lambda amt: _coin_legal(amt, goal), _coin_apply,
            move_cost=_coin_move_cost,
            heuristic=lambda amt: _coin_heuristic(amt, goal),
        )
        assert status == OK
        cost, states, moves = result
        assert len(states) == len(moves) + 1
        for i, mv in enumerate(moves):
            assert _coin_apply(states[i], mv) == states[i + 1]

    def test_on_improvement_called(self):
        goal = 30
        improvements = []
        status, result = ida_star(
            0, lambda amt: amt == goal,
            lambda amt: _coin_legal(amt, goal), _coin_apply,
            move_cost=_coin_move_cost,
            heuristic=lambda amt: _coin_heuristic(amt, goal),
            on_improvement=lambda r: improvements.append(r),
        )
        assert status == OK
        assert len(improvements) >= 1
        assert improvements[-1][0] == result[0]


class TestIdaStarWeighted:

    def test_weighted_avoids_expensive_path(self):
        status, result = ida_star(
            "A", lambda s: s == "D",
            _graph_legal(GRAPH_ABD), _graph_apply,
            move_cost=_graph_cost(GRAPH_ABD),
            heuristic=lambda s: 0.0,
        )
        assert status == OK
        assert result[0] == 2.0
        assert result[1] == ["A", "B", "D"]


# ===========================================================================
#  DFBnB tests
# ===========================================================================

class TestDfbnbOracle:

    @pytest.mark.parametrize("goal", [1, 5, 10, 15, 25, 30, 63])
    def test_coin_change_matches_dijkstra(self, goal):
        legal = lambda amt: _coin_legal(amt, goal)
        heuristic = lambda amt: _coin_heuristic(amt, goal)
        is_goal = lambda amt: amt == goal

        status, result = dfbnb(
            0, is_goal, legal, _coin_apply,
            move_cost=_coin_move_cost, heuristic=heuristic,
        )
        d_status, d_result = dijkstra(
            0, is_goal, legal, _coin_apply,
            key=lambda amt: amt,
        )
        assert status == OK
        assert d_status == OK
        assert result[0] == d_result[0]

    def test_dag_matches_dijkstra(self):
        """DFBnB is a tree search — test on a DAG (no cycles) to avoid infinite recursion."""
        # Diamond DAG:  0 -> 1 (cost 1), 0 -> 2 (cost 3), 1 -> 3 (cost 1), 2 -> 3 (cost 1)
        # Optimal 0->3: 0->1->3 cost 2
        dag = {0: [(1, 1.0), (2, 3.0)], 1: [(3, 1.0)], 2: [(3, 1.0)], 3: []}

        status, result = dfbnb(
            0, lambda s: s == 3,
            _graph_legal(dag), _graph_apply,
            move_cost=_graph_cost(dag),
            heuristic=lambda s: 0.0,
        )
        d_status, d_result = dijkstra(
            0, lambda s: s == 3,
            _graph_legal(dag), _graph_apply,
            move_cost=_graph_cost(dag),
        )
        assert status == OK
        assert d_status == OK
        assert result[0] == d_result[0]


class TestDfbnbKnownSolutions:

    def test_coin_change_63(self):
        goal = 63
        status, result = dfbnb(
            0, lambda amt: amt == goal,
            lambda amt: _coin_legal(amt, goal), _coin_apply,
            move_cost=_coin_move_cost,
            heuristic=lambda amt: _coin_heuristic(amt, goal),
        )
        assert status == OK
        assert result[0] == 6

    def test_coin_change_30(self):
        goal = 30
        status, result = dfbnb(
            0, lambda amt: amt == goal,
            lambda amt: _coin_legal(amt, goal), _coin_apply,
            move_cost=_coin_move_cost,
            heuristic=lambda amt: _coin_heuristic(amt, goal),
        )
        assert status == OK
        assert result[0] == 2

    def test_single_step(self):
        status, result = dfbnb(
            0, lambda s: s == 5,
            lambda s: [5] if s == 0 else [],
            lambda s, m: m,
            move_cost=lambda s, m: 3.0,
            heuristic=lambda s: 0.0,
        )
        assert status == OK
        cost, states, moves = result
        assert cost == 3.0
        assert states == [0, 5]
        assert moves == [5]


class TestDfbnbEdgeCases:

    def test_no_solution(self):
        status, result = dfbnb(
            0, lambda s: s == 100,
            lambda s: [],
            lambda s, m: s,
            move_cost=lambda s, m: 1.0,
            heuristic=lambda s: 0.0,
        )
        assert status == NOSOLUTION
        assert result is None

    def test_start_is_goal(self):
        status, result = dfbnb(
            42, lambda s: s == 42,
            lambda s: [],
            lambda s, m: s,
            move_cost=lambda s, m: 1.0,
            heuristic=lambda s: 0.0,
        )
        assert status == OK
        cost, states, moves = result
        assert cost == 0
        assert states == [42]
        assert moves == []

    def test_time_budget_returns_time(self):
        goal = 9999
        status, _ = dfbnb(
            0, lambda s: s == goal,
            lambda s: [1] if s < goal else [],
            lambda s, m: s + m,
            move_cost=lambda s, m: 1.0,
            heuristic=lambda s: 0.0,
            time_budget_s=0.0,
        )
        assert status == TIME

    def test_path_reconstruction(self):
        goal = 15
        status, result = dfbnb(
            0, lambda amt: amt == goal,
            lambda amt: _coin_legal(amt, goal), _coin_apply,
            move_cost=_coin_move_cost,
            heuristic=lambda amt: _coin_heuristic(amt, goal),
        )
        assert status == OK
        cost, states, moves = result
        assert len(states) == len(moves) + 1
        for i, mv in enumerate(moves):
            assert _coin_apply(states[i], mv) == states[i + 1]

    def test_on_improvement_called(self):
        goal = 30
        improvements = []
        status, result = dfbnb(
            0, lambda amt: amt == goal,
            lambda amt: _coin_legal(amt, goal), _coin_apply,
            move_cost=_coin_move_cost,
            heuristic=lambda amt: _coin_heuristic(amt, goal),
            on_improvement=lambda r: improvements.append(r),
        )
        assert status == OK
        assert len(improvements) >= 1
        assert improvements[-1][0] == result[0]


class TestDfbnbWeighted:

    def test_weighted_avoids_expensive_path(self):
        status, result = dfbnb(
            "A", lambda s: s == "D",
            _graph_legal(GRAPH_ABD), _graph_apply,
            move_cost=_graph_cost(GRAPH_ABD),
            heuristic=lambda s: 0.0,
        )
        assert status == OK
        assert result[0] == 2.0
        assert result[1] == ["A", "B", "D"]


# ===========================================================================
#  Dijkstra tests
# ===========================================================================

class TestDijkstra:

    def test_coin_change_63(self):
        goal = 63
        status, result = dijkstra(
            0, lambda amt: amt == goal,
            lambda amt: _coin_legal(amt, goal), _coin_apply,
            key=lambda amt: amt,
        )
        assert status == OK
        assert result[0] == 6

    def test_no_solution(self):
        status, result = dijkstra(0, lambda s: s == 100, lambda s: [], lambda s, m: s)
        assert status == NOSOLUTION
        assert result is None

    def test_start_is_goal(self):
        status, result = dijkstra(
            42, lambda s: s == 42,
            lambda s: [], lambda s, m: s,
        )
        assert status == OK
        cost, states, moves = result
        assert cost == 0
        assert states == [42]
        assert moves == []

    def test_weighted(self):
        status, result = dijkstra(
            "A", lambda s: s == "D",
            _graph_legal(GRAPH_ABD), _graph_apply,
            move_cost=_graph_cost(GRAPH_ABD),
        )
        assert status == OK
        cost, states, _ = result
        assert cost == 2.0
        assert states == ["A", "B", "D"]

    def test_path_reconstruction(self):
        goal = 30
        status, result = dijkstra(
            0, lambda amt: amt == goal,
            lambda amt: _coin_legal(amt, goal), _coin_apply,
            key=lambda amt: amt,
        )
        assert status == OK
        cost, states, moves = result
        assert len(states) == len(moves) + 1
        for i, mv in enumerate(moves):
            assert _coin_apply(states[i], mv) == states[i + 1]


# ===========================================================================
#  Cross-algorithm consistency
# ===========================================================================

class TestCrossAlgorithm:
    """All four algorithms agree on optimal cost for the same problems."""

    @pytest.mark.parametrize("goal", [10, 25, 30, 63])
    def test_all_agree_on_coin_change(self, goal):
        legal = lambda amt: _coin_legal(amt, goal)
        heuristic = lambda amt: _coin_heuristic(amt, goal)
        is_goal = lambda amt: amt == goal

        a_status, a_result = astar(
            0, is_goal, legal, _coin_apply,
            heuristic=heuristic, key=lambda amt: amt,
        )
        d_status, d_result = dijkstra(
            0, is_goal, legal, _coin_apply,
            key=lambda amt: amt,
        )
        ida_status, ida_result = ida_star(
            0, is_goal, legal, _coin_apply,
            move_cost=_coin_move_cost, heuristic=heuristic,
        )
        dfbnb_status, dfbnb_result = dfbnb(
            0, is_goal, legal, _coin_apply,
            move_cost=_coin_move_cost, heuristic=heuristic,
        )

        assert a_status == OK
        assert d_status == OK
        assert ida_status == OK
        assert dfbnb_status == OK
        assert a_result[0] == d_result[0] == ida_result[0] == dfbnb_result[0]


# ===========================================================================
#  Search algorithm edge cases (TESTING.md #5)
# ===========================================================================

class TestZeroCostMoves:

    def test_astar_zero_cost_edges(self):
        """A* handles zero-cost edges correctly."""
        # 0 --0--> 1 --0--> 2 --1--> 3
        edges = {0: [(1, 0.0)], 1: [(2, 0.0)], 2: [(3, 1.0)], 3: []}
        status, result = astar(
            0, lambda s: s == 3,
            _graph_legal(edges), _graph_apply,
            move_cost=_graph_cost(edges),
        )
        assert status == OK
        cost, states, _ = result
        assert cost == 1.0
        assert states == [0, 1, 2, 3]

    def test_dijkstra_zero_cost_edges(self):
        """Dijkstra handles zero-cost edges correctly."""
        edges = {0: [(1, 0.0)], 1: [(2, 0.0)], 2: [(3, 1.0)], 3: []}
        status, result = dijkstra(
            0, lambda s: s == 3,
            _graph_legal(edges), _graph_apply,
            move_cost=_graph_cost(edges),
        )
        assert status == OK
        cost, states, _ = result
        assert cost == 1.0
        assert states == [0, 1, 2, 3]


class TestMultipleGoals:

    def test_astar_finds_nearest_goal(self):
        """When multiple states satisfy is_goal, A* returns the cheapest."""
        # 0 --1--> 1 (goal), 0 --5--> 2 (goal)
        edges = {0: [(1, 1.0), (2, 5.0)], 1: [], 2: []}
        status, result = astar(
            0, lambda s: s in (1, 2),
            _graph_legal(edges), _graph_apply,
            move_cost=_graph_cost(edges),
        )
        assert status == OK
        cost, states, _ = result
        assert cost == 1.0
        assert states[-1] == 1

    def test_dijkstra_finds_nearest_goal(self):
        edges = {0: [(1, 1.0), (2, 5.0)], 1: [], 2: []}
        status, result = dijkstra(
            0, lambda s: s in (1, 2),
            _graph_legal(edges), _graph_apply,
            move_cost=_graph_cost(edges),
        )
        assert status == OK
        cost, states, _ = result
        assert cost == 1.0
        assert states[-1] == 1


class TestIdaStarTimeBudgetRealistic:

    def test_time_budget_with_incumbent(self):
        """IDA* with a tight budget on coin-change may find a suboptimal incumbent."""
        goal = 99
        status, result = ida_star(
            0, lambda amt: amt == goal,
            lambda amt: _coin_legal(amt, goal), _coin_apply,
            move_cost=_coin_move_cost,
            heuristic=lambda amt: _coin_heuristic(amt, goal),
            time_budget_s=0.0,
        )
        # With instant timeout, either TIME (possibly with incumbent) or OK
        assert status in (TIME, OK)


class TestDfbnbMultipleImprovements:

    def test_improvements_have_decreasing_costs(self):
        """DFBnB on a DAG where DFS encounters suboptimal solutions first."""
        # DAG: 0 --10--> 1 (goal), 0 --1--> 2 --1--> 1 (goal)
        # DFS explores 0->1 first (cost 10), then 0->2->1 (cost 2)
        edges = {0: [(1, 10.0), (2, 1.0)], 2: [(1, 1.0)], 1: []}
        improvements = []
        status, result = dfbnb(
            0, lambda s: s == 1,
            _graph_legal(edges), _graph_apply,
            move_cost=_graph_cost(edges),
            heuristic=lambda s: 0.0,
            on_improvement=lambda r: improvements.append(r[0]),
        )
        assert status == OK
        assert result[0] == 2.0
        # If multiple improvements, costs should be strictly decreasing
        if len(improvements) > 1:
            for i in range(1, len(improvements)):
                assert improvements[i] < improvements[i - 1]


class TestIdaStarBoundProgression:

    def test_on_improvement_costs_non_increasing(self):
        """IDA* on_improvement callbacks have non-increasing costs."""
        goal = 63
        improvements = []
        ida_star(
            0, lambda amt: amt == goal,
            lambda amt: _coin_legal(amt, goal), _coin_apply,
            move_cost=_coin_move_cost,
            heuristic=lambda amt: _coin_heuristic(amt, goal),
            on_improvement=lambda r: improvements.append(r[0]),
        )
        for i in range(1, len(improvements)):
            assert improvements[i] <= improvements[i - 1]


# ===========================================================================
#  Dijkstra standalone (TESTING.md #6)
# ===========================================================================

class TestDijkstraStandalone:

    def test_key_none_uses_state_identity(self):
        """With key=None (default), states must be hashable; verify works with ints."""
        status, result = dijkstra(
            0, lambda s: s == 3,
            lambda s: [1] if s < 3 else [],
            lambda s, m: s + m,
        )
        assert status == OK
        cost, states, moves = result
        assert cost == 3
        assert states == [0, 1, 2, 3]

    def test_stale_heap_entry_single_expansion(self):
        """A node pushed twice with improving g-scores is only expanded once."""
        # Graph: 0 --5--> 2, 0 --1--> 1 --1--> 2
        # Node 2 gets pushed with g=5, then g=2; the g=5 entry is stale.
        edges = {0: [(2, 5.0), (1, 1.0)], 1: [(2, 1.0)], 2: [(3, 1.0)], 3: []}
        expansion_count = {}

        def counting_legal(s):
            expansion_count[s] = expansion_count.get(s, 0) + 1
            return _graph_legal(edges)(s)

        status, result = dijkstra(
            0, lambda s: s == 3,
            counting_legal, _graph_apply,
            move_cost=_graph_cost(edges),
        )
        assert status == OK
        assert result[0] == 3.0
        # Node 2 should be expanded only once (stale entry skipped)
        assert expansion_count.get(2, 0) == 1

    def test_equal_cost_paths(self):
        """Multiple optimal paths exist; verify cost is correct regardless of which path."""
        # Diamond: 0 --1--> 1 --1--> 3, 0 --1--> 2 --1--> 3
        edges = {0: [(1, 1.0), (2, 1.0)], 1: [(3, 1.0)], 2: [(3, 1.0)], 3: []}
        status, result = dijkstra(
            0, lambda s: s == 3,
            _graph_legal(edges), _graph_apply,
            move_cost=_graph_cost(edges),
        )
        assert status == OK
        cost, states, _ = result
        assert cost == 2.0
        assert len(states) == 3  # start + 1 intermediate + goal
        assert states[0] == 0
        assert states[-1] == 3
