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

### Adversarial (two-player) search

| Function | Description |
|---|---|
| `negamax_alpha_beta` | Negamax + alpha-beta pruning + PVS + optional transposition table |
| `iterative_deepening` | Iterative-deepening wrapper with time budgets and aspiration windows |
| `iterative_deepening_scored` | Scores every root move; supports softmax sampling for diverse play |
| `plain_minimax` | Brute-force negamax without pruning (correctness oracle) |

### Shortest-path / optimization search

| Function | Description |
|---|---|
| `astar` | A\* graph search with admissible heuristic |
| `ida_star` | Iterative-deepening A\* (memory-efficient) |
| `dfbnb` | Depth-first branch-and-bound |
| `dijkstra` | Uniform-cost search (correctness oracle for A\*) |

All shortest-path algorithms return `(status, result)` where `status` is one of the
exported constants `OK`, `NOSOLUTION`, `TIME`, or `LIMIT`.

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

## Examples

See the [`examples/`](examples/) directory for complete working examples:

- **[`nim.py`](examples/nim.py)** — Nim solved with `negamax_alpha_beta` + `iterative_deepening`
- **[`coins.py`](examples/coins.py)** — Coin change via `astar` (fewest coins)
- **[`tictactoe.py`](examples/tictactoe.py)** — Tic-tac-toe with heuristic evaluation
- **[`connect4.py`](examples/connect4.py)** — Connect 4 with `iterative_deepening_scored` and softmax sampling

## License

MIT
