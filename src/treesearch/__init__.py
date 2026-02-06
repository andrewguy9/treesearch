"""
treesearch — generic tree-search algorithms for games and optimization.

Algorithms
----------
- negamax_alpha_beta : Negamax with alpha-beta pruning and optional transposition table
- iterative_deepening : Iterative-deepening wrapper around negamax
- astar : A* graph search
- ida_star : Iterative-deepening A*
- dfbnb : Depth-first branch-and-bound
"""

__version__ = "0.1.0"

from treesearch.alpha_beta import negamax_alpha_beta, iterative_deepening, TTEntry, SearchStats
from treesearch.astar import astar
from treesearch.ida_star import ida_star
from treesearch.dfbnb import dfbnb

__all__ = [
    "negamax_alpha_beta",
    "iterative_deepening",
    "TTEntry",
    "SearchStats",
    "astar",
    "ida_star",
    "dfbnb",
]
