"""
treesearch — generic tree-search algorithms for games and optimization.

Algorithms
----------
- plain_minimax : Brute-force negamax (correctness reference, no pruning)
- negamax_alpha_beta : Negamax with alpha-beta pruning and optional transposition table
- iterative_deepening : Iterative-deepening wrapper around negamax
- astar : A* graph search
- ida_star : Iterative-deepening A*
- dfbnb : Depth-first branch-and-bound
- dijkstra : Brute-force uniform-cost search (correctness oracle for A*)
"""

__version__ = "0.1.0"

from treesearch.minimax import plain_minimax
from treesearch.alpha_beta import negamax_alpha_beta, iterative_deepening, TTEntry, SearchStats
from treesearch.astar import astar
from treesearch.ida_star import ida_star
from treesearch.dfbnb import dfbnb
from treesearch.dijkstra import dijkstra

__all__ = [
    "plain_minimax",
    "negamax_alpha_beta",
    "iterative_deepening",
    "TTEntry",
    "SearchStats",
    "astar",
    "ida_star",
    "dfbnb",
    "dijkstra",
]
