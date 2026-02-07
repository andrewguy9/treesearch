"""Coin change — find the fewest coins that sum to a target amount.

Demonstrates ``astar`` with an admissible heuristic (ceil of remaining
amount divided by the largest coin).  States are running totals; moves
are coin values.

Usage::

    python examples/coins.py 63
"""

from collections import Counter
from math import ceil, gcd
from functools import reduce
from typing import Tuple

from treesearch import astar, OK

COINS: Tuple[int, ...] = (1, 5, 10, 25)

def solve_change_astar(goal: int, coins: Tuple[int, ...] = COINS):
    if goal < 0:
        raise ValueError("goal must be >= 0")

    # Feasibility quick check (optional but nice)
    g = reduce(gcd, coins)
    if goal % g != 0:
        raise ValueError("No exact change possible with given coin set")

    start = 0
    maxc = max(coins)

    is_goal   = lambda amt: amt == goal
    legal     = lambda amt: (c for c in coins if amt + c <= goal)
    apply     = lambda amt, mv: amt + mv
    move_cost = lambda amt, mv: 1.0  # minimize number of coins
    heuristic = lambda amt: float(ceil((goal - amt) / maxc)) if amt < goal else 0.0
    key       = lambda amt: amt      # amounts are small & unique

    status, result = astar(
        start, is_goal, legal, apply,
        move_cost=move_cost, heuristic=heuristic, key=key
    )
    if status != OK:
        raise ValueError(f"No solution: {status}")
    total_cost, states, moves = result

    # Summarize solution (counts per coin in original order)
    cnt = Counter(moves)
    counts = tuple(cnt.get(c, 0) for c in coins)
    return int(total_cost), counts, moves

def play_coins(goal: int, coins: Tuple[int, ...] = COINS) -> Tuple[int, Tuple[int, ...]]:
    cost, counts, moves = solve_change_astar(goal, coins)
    # Print running counts + running total (like your demo)
    running = [0]*len(coins)
    total = 0
    idx = {c:i for i,c in enumerate(coins)}
    for mv in moves:
        running[idx[mv]] += 1
        total += mv
        print(tuple(running), total)
    print(f"Final: counts={counts} total={total} coins={cost}")
    return cost, counts

if __name__ == "__main__":
    import sys
    goal = int(sys.argv[1])
    print(f"Goal: {goal}")
    play_coins(goal)
