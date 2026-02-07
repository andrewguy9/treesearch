# Test project plan

Current state: 233 tests across three files, ~4.0s.

| File | Tests | Covers |
|---|---|---|
| `tests/test_alpha_beta.py` | 115 | `negamax_alpha_beta`, `iterative_deepening`, TT flags, PVS (with `plain_minimax` as oracle) |
| `tests/test_minimax.py` | 43 | `plain_minimax` standalone |
| `tests/test_search.py` | 75 | `astar`, `ida_star`, `dfbnb`, `dijkstra` (with `dijkstra` as oracle) |

---

## 1. Standalone minimax tests — `tests/test_minimax.py`

`plain_minimax` has zero direct tests. It's only exercised as an oracle
inside `test_alpha_beta.py`. If someone breaks it, failures would blame
alpha-beta rather than minimax.

- Known Nim values: `n % 4 == 0` → loss (score < 0), else win (score > 0)
- Known TTT values: empty board → draw (score == 0)
- Terminal state: depth > 0 but `is_terminal` true → returns eval, move=None
- Depth 0: returns eval without recursing, move=None
- No legal moves at non-terminal: returns eval, move=None
- Single legal move: returns that move
- Side-to-move sign flip: same position, opposite side → negated score
- Best move is actually best: apply each legal move, recurse, confirm the
  returned move achieves the returned score

## 2. Iterative deepening gaps — add to `tests/test_alpha_beta.py`

- Time budget mid-search: use a problem large enough that depth 1 completes
  but depth 20 doesn't, set `time_budget_s` to a small real value (e.g. 0.01),
  verify `stats["depth"]` is between 1 and max_depth exclusive
- Aspiration fail-low / fail-high: use a position where score swings between
  depths (e.g. Nim positions near threshold), verify final score still matches
  full-window search
- `on_depth` callback receives increasing depth values from 1 to final depth
  and stats dict has expected keys at each call
- Stats accumulation: `stats["nodes"]` is monotonically non-decreasing across
  `on_depth` callbacks (since SearchStats accumulates)

## 3. Alpha-beta TT flag coverage — add to `tests/test_alpha_beta.py`

- After a full search, inspect the transposition table directly:
  - At least one EXACT entry exists
  - At least one LOWERBOUND entry exists (from beta cutoffs)
  - At least one UPPERBOUND entry exists (from fail-low)
- TT entry with insufficient depth is ignored: insert a shallow entry, search
  at greater depth, verify result matches no-TT search

## 4. PVS re-search path — add to `tests/test_alpha_beta.py`

The PVS zero-window probe and re-search are only tested implicitly via
move-order independence. Add a direct test:

- Instrument `_search` calls (via a wrapper around `apply_move` that counts
  calls) on a position known to trigger PVS re-search
- Verify more nodes are searched than a pure full-window search on the same
  position would produce (proving the re-search path was taken), OR verify
  score matches full-window search on a position where PVS probe is likely
  to fail high

## 5. Search algorithm edge cases — add to `tests/test_search.py`

- Zero-cost moves: graph with 0-cost edges, verify A* and Dijkstra find
  the correct path and cost
- Multiple goals: `is_goal` matches more than one state, verify A* returns
  the closest one
- `ida_star` / `dfbnb` with realistic `time_budget_s`: a problem that takes
  measurable time, budget of ~0.05s, verify status is "TIME" and incumbent
  (if any) has correct path reconstruction
- `ida_star` bound progression: on a problem with non-unit costs, verify
  that `on_improvement` is called with strictly decreasing costs
- `dfbnb` multiple improvements: on a problem where DFS finds a suboptimal
  solution first, verify `on_improvement` fires more than once with
  decreasing costs

## 6. Dijkstra standalone — add to `tests/test_search.py`

Dijkstra is well-tested as an oracle but has few standalone tests:

- Key=None (default): states must be hashable; verify works with ints
- Stale heap entry: construct a scenario where a node gets pushed twice
  with improving g-scores, verify it's only expanded once (count via
  `legal_moves` wrapper)
- Equal-cost paths: multiple optimal paths exist, verify returned cost is
  correct (path may vary)

---

## Status

All items complete.

| # | Item | Status |
|---|---|---|
| 1 | Standalone minimax tests | Done — 43 tests in `test_minimax.py` |
| 2 | Iterative deepening gaps | Done — 4 tests added to `test_alpha_beta.py` |
| 3 | TT flag coverage | Done — 4 tests added to `test_alpha_beta.py` |
| 4 | PVS re-search path | Done — 2 tests added to `test_alpha_beta.py` |
| 5 | Search algorithm edge cases | Done — 7 tests added to `test_search.py` |
| 6 | Dijkstra standalone | Done — 3 tests added to `test_search.py` |
