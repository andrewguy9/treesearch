"""
treesearch — generic tree-search algorithms for games and optimization.

Adversarial (two-player) search
-------------------------------
- ``plain_minimax``              Brute-force negamax (correctness oracle)
- ``negamax_alpha_beta``         Negamax + alpha-beta + PVS + optional TT
- ``iterative_deepening``        Iterative-deepening wrapper with time budgets
- ``iterative_deepening_scored`` Scores all root moves; softmax sampling

Shortest-path / optimization search
------------------------------------
- ``astar``      A* graph search
- ``ida_star``   Iterative-deepening A* (memory-efficient)
- ``dfbnb``      Depth-first branch-and-bound
- ``dijkstra``   Uniform-cost search (correctness oracle for A*)

All shortest-path algorithms return ``(status, result)`` where *status* is
one of the exported constants ``OK``, ``TIME``, ``NOSOLUTION``, or ``LIMIT``.
"""

__version__ = "0.1.0"

from treesearch.minimax import plain_minimax
from treesearch.alpha_beta import (
    negamax_alpha_beta, iterative_deepening, iterative_deepening_scored,
    TTEntry, SearchStats, EXACT, LOWERBOUND, UPPERBOUND,
)
from treesearch._status import OK, TIME, NOSOLUTION, LIMIT
from treesearch.astar import astar
from treesearch.ida_star import ida_star
from treesearch.dfbnb import dfbnb
from treesearch.dijkstra import dijkstra

__all__ = [
    "plain_minimax",
    "negamax_alpha_beta",
    "iterative_deepening",
    "iterative_deepening_scored",
    "TTEntry",
    "SearchStats",
    "EXACT",
    "LOWERBOUND",
    "UPPERBOUND",
    "OK",
    "TIME",
    "NOSOLUTION",
    "LIMIT",
    "astar",
    "ida_star",
    "dfbnb",
    "dijkstra",
]
