# treesearch

Generic tree-search algorithms for games and optimization problems.

## Features

- **Callback-driven** — Every algorithm is parameterized by plain functions you
  supply (`legal_moves`, `apply_move`, `evaluate`, `heuristic`, …). There are
  no base classes to inherit from or protocols to satisfy.
- **Bring your own state** — States and moves can be any Python object:
  dataclasses, named tuples, ints, strings — whatever fits your problem.
  The library never inspects or mutates them.
- **Intermediate results** — The anytime algorithms (`iterative_deepening`,
  `ida_star`, `dfbnb`) support time budgets and return the best result found so
  far when time runs out. `ida_star` and `dfbnb` also accept an
  `on_improvement` callback that is invoked each time a better solution is
  discovered, so you can stream progress in real time.
- **No dependencies** — Pure Python, standard-library only.

## Algorithms

| Function | Description |
|---|---|
| `negamax_alpha_beta` | Negamax with alpha-beta pruning and optional transposition table |
| `iterative_deepening` | Iterative-deepening wrapper with time budgets |
| `astar` | A\* graph search with admissible heuristic |
| `ida_star` | Iterative-deepening A\* (memory-efficient) |
| `dfbnb` | Depth-first branch-and-bound |

## Installation

```bash
pip install treesearch
```

Or for development:

```bash
git clone https://github.com/andrewthomson/treesearch.git
cd treesearch
pip install -e .
```

## Quick start

### Adversarial search (Nim)

```python
from dataclasses import dataclass
from treesearch import negamax_alpha_beta

@dataclass(frozen=True)
class Nim:
    stones: int

score, best_move = negamax_alpha_beta(
    Nim(17), depth=20, alpha=float("-inf"), beta=float("inf"), side_to_move=+1,
    legal_moves=lambda s, _: range(1, min(3, s.stones) + 1),
    apply_move=lambda s, mv, _: Nim(s.stones - mv),
    is_terminal=lambda s: s.stones == 0,
    evaluate=lambda s, side: float("-inf") if s.stones == 0 else 1.0,
)
print(f"Take {best_move} stones (score: {score})")
```

### Shortest-path search (coin change with A\*)

```python
from math import ceil
from treesearch import astar

COINS = (1, 5, 10, 25)
goal = 63

cost, states, moves = astar(
    0,
    is_goal=lambda amt: amt == goal,
    legal_moves=lambda amt: (c for c in COINS if amt + c <= goal),
    apply_move=lambda amt, mv: amt + mv,
    move_cost=lambda amt, mv: 1.0,
    heuristic=lambda amt: ceil((goal - amt) / max(COINS)),
    key=lambda amt: amt,
)
print(f"Minimum coins: {int(cost)}, moves: {moves}")
```

### IDA\* and DFBnB

`ida_star` and `dfbnb` share the same callback-based interface and return
`(status, result)` where status is `"OK"`, `"TIME"`, or `"NOSOLUTION"`.

```python
from treesearch import ida_star, dfbnb

status, result = ida_star(
    start_state, is_goal, legal_moves, apply_move,
    move_cost=move_cost, heuristic=heuristic,
)

status, result = dfbnb(
    start_state, is_goal, legal_moves, apply_move,
    move_cost=move_cost, heuristic=heuristic,
)
```

## Examples

See the [`examples/`](examples/) directory for complete working examples:

- **`nim.py`** — Nim solved with negamax + iterative deepening
- **`tictactoe.py`** — Tic-tac-toe with heuristic evaluation
- **`connect4.py`** — Connect 4 AI vs AI or human vs AI
- **`coins.py`** — Coin change via adversarial search (iterative deepening)
- **`coins2.py`** — Coin change via A\* search

## License

MIT
