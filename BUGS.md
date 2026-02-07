# Bugs

## 1. A* missing stale-entry skip

**File:** `src/treesearch/astar.py:36`

After `heappop`, there is no check for `g > g_score[k]`. A state can be
expanded multiple times when its g-score was improved after an earlier push.
Add `if g > g_score.get(k, float("inf")): continue` after the pop.

## 2. ~~`coins.py` misuses negamax for a single-agent problem~~ FIXED

Replaced `coins.py` with the correct A\* implementation (formerly `coins2.py`)
and removed the old negamax-based version.

## 3. ~~Mutable `List` inside frozen dataclass~~ FIXED

Was in old `coins.py` Purse dataclass. The old coins.py has been replaced
with an A\* implementation that doesn't use a Purse dataclass.

## 4. Dead fallback code in `iterative_deepening`

**File:** `src/treesearch/alpha_beta.py:139-150`

`best` can never be `None` after the loop since `range(1, max_depth+1)` always
runs at least once. This is dead code; `max_depth <= 0` should raise
`ValueError` instead.

## 5. Bare `TimeoutError` catch

**Files:** `src/treesearch/ida_star.py:64`, `src/treesearch/dfbnb.py:37`

If user callbacks raise `TimeoutError` for unrelated reasons, it gets silently
swallowed. Use a private sentinel exception.

## 6. `negamax_alpha_beta` computes `key()` twice

**File:** `src/treesearch/alpha_beta.py:44,102`

The key is computed once for TT probe and again for TT store. Could save and
reuse.

## 7. Magic strings for TT flags and status codes

**Files:** `src/treesearch/alpha_beta.py:48-53,97-101`,
`src/treesearch/ida_star.py`, `src/treesearch/dfbnb.py`

TT flags (`"EXACT"`, `"LOWERBOUND"`, `"UPPERBOUND"`) and status codes (`"OK"`,
`"TIME"`, `"NOSOLUTION"`) are bare strings. A typo would silently produce wrong
behavior. Should be enums or module-level constants.

## 8. `nim.py` runs at import time

**File:** `examples/nim.py:29-49`

All game logic executes at module top level, not inside
`if __name__ == "__main__"`. Importing the module triggers search and output.

## 9. ~~Unused `import os` in `coins.py`~~ FIXED

Eliminated when coins.py was replaced with the A\* implementation.

## 10. ~~Debug leftover in `connect4.py`~~ FIXED

`CPU_MOVE_TIME` was removed when connect4.py was refactored to use argparse
with a `--time` flag.

## 11. Inconsistent API defaults

`astar` provides defaults for `move_cost` and `heuristic`; `ida_star` and
`dfbnb` require both as mandatory keyword arguments. Should be consistent.

## 12. Inconsistent error handling across algorithms

`astar` raises `ValueError` on failure; `ida_star`/`dfbnb` return a status
string. Callers must use different patterns for the same family of algorithms.
