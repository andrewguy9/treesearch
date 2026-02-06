from dataclasses import dataclass
from typing import Iterable, Tuple, Hashable, List, Optional, Dict, Any

from treesearch import iterative_deepening

# ======== Game model ========

W, H = 7, 6  # columns, rows

@dataclass(frozen=True)
class C4:
    # cols[c] is a tuple bottom-up of pieces in column c (1 = X, -1 = O)
    cols: Tuple[Tuple[int, ...], ...]  # length 7, each up to length 6
    last_col: int = -1                 # -1 if no moves yet

    def pretty(self) -> str:
        sym = { 1: "X", -1: "O", 0: "." }
        rows = []
        for r in range(H-1, -1, -1):
            row = []
            for c in range(W):
                col = self.cols[c]
                row.append(sym[col[r]] if r < len(col) else sym[0])
            rows.append(" ".join(row))
        return "\n".join(rows) + "\n" + "0 1 2 3 4 5 6"

def start_c4() -> C4:
    return C4(cols=tuple(() for _ in range(W)))

# -------- helpers --------

def _cell(s: C4, c: int, r: int) -> int:
    col = s.cols[c]
    return col[r] if 0 <= r < len(col) else 0

def _winner(s: C4) -> int:
    """Return 1 if X has 4, -1 if O has 4, else 0. Checks from last move for speed."""
    if s.last_col < 0: 
        return 0
    c0 = s.last_col
    r0 = len(s.cols[c0]) - 1
    if r0 < 0: 
        return 0
    piece = s.cols[c0][r0]
    def count_dir(dc: int, dr: int) -> int:
        c, r = c0 + dc, r0 + dr
        n = 0
        while 0 <= c < W and 0 <= r < H and _cell(s, c, r) == piece:
            n += 1
            c += dc; r += dr
        return n
    # directions: horiz, vert, diag /, diag \
    for dc, dr in [(1,0), (0,1), (1,1), (1,-1)]:
        total = 1 + count_dir(dc, dr) + count_dir(-dc, -dr)
        if total >= 4:
            return piece
    return 0

def _board_full(s: C4) -> bool:
    return all(len(col) == H for col in s.cols)

# ======== Adapters for the generic engine ========

def legal_moves_c4(s: C4, side: int) -> Iterable[int]:
    return (c for c in range(W) if len(s.cols[c]) < H)

def apply_move_c4(s: C4, mv: int, side: int) -> C4:
    if mv < 0 or mv >= W or len(s.cols[mv]) >= H:
        raise ValueError("Illegal move")
    new_cols = list(s.cols)
    new_cols[mv] = new_cols[mv] + (side,)
    return C4(cols=tuple(new_cols), last_col=mv)

def is_terminal_c4(s: C4) -> bool:
    return _winner(s) != 0 or _board_full(s)

def evaluate_c4(s: C4, side_to_move: int) -> float:
    """
    Heuristic: windows-of-4 scoring + center bias.
    Returns score from the perspective of 'side_to_move' (negamax style).
    """
    w = _winner(s)
    if w != 0:
        # If side_to_move has just won, it's +inf for them; if the opponent won, -inf.
        return float("+inf") if w == side_to_move else float("-inf")
    if _board_full(s):
        return 0.0

    def score_window(w4: List[int]) -> int:
        own = w4.count(1); opp = w4.count(-1); empty = 4 - own - opp
        if own and opp:  # blocked
            return 0
        s = 0
        # Favor threats; penalize opponent threats more than you reward your own (defense first).
        if own == 3 and empty == 1: s += 100
        elif own == 2 and empty == 2: s += 10
        elif own == 1 and empty == 3: s += 1
        if opp == 3 and empty == 1: s -= 120
        elif opp == 2 and empty == 2: s -= 12
        elif opp == 1 and empty == 3: s -= 1
        return s

    raw = 0

    # Center preference
    center_col = s.cols[W // 2]
    raw += 3 * center_col.count(1)
    raw -= 3 * center_col.count(-1)

    # Horizontal
    for r in range(H):
        for c in range(W - 3):
            raw += score_window([_cell(s, c+i, r) for i in range(4)])
    # Vertical
    for c in range(W):
        for r in range(H - 3):
            raw += score_window([_cell(s, c, r+i) for i in range(4)])
    # Diagonal /
    for c in range(W - 3):
        for r in range(3, H):
            raw += score_window([_cell(s, c+i, r-i) for i in range(4)])
    # Diagonal \
    for c in range(W - 3):
        for r in range(H - 3):
            raw += score_window([_cell(s, c+i, r+i) for i in range(4)])

    return side_to_move * float(raw)

def key_c4(s: C4, side: int) -> Hashable:
    return (s.cols, side)

def _immediate_winning_moves(s: C4, side: int) -> List[int]:
    wins = []
    for c in range(W):
        if len(s.cols[c]) < H:
            if _winner(apply_move_c4(s, c, side)) == side:
                wins.append(c)
    return wins

def order_moves_c4(s: C4, moves: Iterable[int], side: int) -> Iterable[int]:
    """
    Immediate wins first, then blocks, then center-out ordering.
    """
    moves = list(moves)
    # Opponent 1-ply wins to block
    opp = -side
    danger = set(_immediate_winning_moves(s, opp))

    def priority(c: int) -> Tuple[int, int]:
        # Win now?
        if c in _immediate_winning_moves(s, side):
            return (1000, 0)
        # Block opponent's win?
        if c in danger:
            return (900, 0)
        # Center-out
        return (100 - abs(c - (W // 2)), 0)

    moves.sort(key=priority, reverse=True)
    return moves

# ======== Convenience wrappers & simulation ========

def best_move_c4(state: C4, side_to_move: int, *, max_depth: int = 10, time_budget_s: float | None = 1.0, on_depth=None, stats=None) -> int:
    score, mv = iterative_deepening(
        state, max_depth=max_depth, side_to_move=side_to_move,
        legal_moves=legal_moves_c4,
        apply_move=apply_move_c4,
        is_terminal=is_terminal_c4,
        evaluate=evaluate_c4,
        key=key_c4,
        order_moves=order_moves_c4,
        time_budget_s=time_budget_s,
        on_depth=on_depth,
        stats=stats,
    )
    if mv is None:
        if is_terminal_c4(state):
            raise ValueError("Terminal position; no legal moves.")
        # Fallback: pick best among shallow legal moves
        lm = list(legal_moves_c4(state, side_to_move))
        if not lm:
            raise ValueError("No legal moves.")
        return lm[0]
    return mv


def play_ai_vs_ai(
    n_games: int = 10,
    time_budget_s: float = 0.5,
    max_depth: int = 10,
    *,
    verbose: bool = False,
    return_traces: bool = False,
) -> Tuple[int, int, int] | Tuple[int, int, int, List[Dict[str, Any]]]:
    """
    Run N AI-vs-AI games, alternating who starts.
    If verbose=True, prints moves + boards like the human demo.
    If return_traces=True, returns a list of dicts with full move/state history.

    Returns:
      (x_wins, o_wins, draws)  OR  (x_wins, o_wins, draws, traces)
    """
    x_w, o_w, d = 0, 0, 0
    traces: List[Dict[str, Any]] = []

    for g in range(n_games):
        s = start_c4()
        side = 1 if (g % 2 == 0) else -1  # X starts on even games, O on odd

        if verbose:
            print(f"\n=== Game {g+1}/{n_games} — {'X' if side==1 else 'O'} to move ===")
            print(s.pretty(), "\n")

        trace = {
            "start_side": side,          # 1 for X, -1 for O
            "moves": [],                 # list of (side, column)
            "states": [s],               # list of C4 states (after each move appended)
            "winner": 0,                 # 1 (X), -1 (O), or 0 (draw)
            "final_state": None,         # filled at end
        }

        while not is_terminal_c4(s):
            mv = best_move_c4(s, side, max_depth=max_depth, time_budget_s=time_budget_s)
            trace["moves"].append((side, mv))
            if verbose:
                print(f"{'X' if side==1 else 'O'} drops in col {mv}")

            s = apply_move_c4(s, mv, side)
            trace["states"].append(s)

            if verbose:
                print(s.pretty(), "\n")

            side = -side

        w = _winner(s)
        trace["winner"] = w
        trace["final_state"] = s
        traces.append(trace)

        if w == 1:
            x_w += 1
            if verbose: print("Result: X wins")
        elif w == -1:
            o_w += 1
            if verbose: print("Result: O wins")
        else:
            d += 1
            if verbose: print("Result: Draw")

    return (x_w, o_w, d, traces) if return_traces else (x_w, o_w, d)


def render_trace(trace: Dict[str, Any]) -> None:
    """
    Pretty-print a single game's trace captured from play_ai_vs_ai(return_traces=True).
    """
    states: List[C4] = trace["states"]
    moves: List[Tuple[int, int]] = trace["moves"]
    start_side: int = trace["start_side"]
    winner: int = trace["winner"]

    print(f"\n=== Rendered Game — {'X' if start_side==1 else 'O'} to move ===")
    # Initial position
    print(states[0].pretty(), "\n")

    for ply, (side, col) in enumerate(moves, start=1):
        print(f"Move {ply}: {'X' if side==1 else 'O'} drops in col {col}")
        print(states[ply].pretty(), "\n")

    print("Final:", "X wins" if winner==1 else "O wins" if winner==-1 else "Draw")

CPU_MOVE_TIME = 5.0

def _print_stats(stats):
    import sys
    score = stats.get("score", 0)
    sign = "+" if score >= 0 else ""
    line = (
        f"  depth={stats.get('depth', 0)}"
        f"  score={sign}{score:.0f}"
        f"  move={stats.get('best_move', '?')}"
        f"  nodes={stats.get('nodes', 0)}"
        f"  tt={stats.get('tt_hits', 0)}"
        f"  cutoffs={stats.get('cutoffs', 0)}"
        f"  {stats.get('elapsed', 0):.1f}s"
    )
    sys.stdout.write("\r" + line)
    sys.stdout.flush()

def play_human_vs_ai():
    """
    Console demo: you are O, AI is X (starts).
    """
    s = start_c4()
    side = 1  # X starts
    print(s.pretty(), "\n")
    while not is_terminal_c4(s):
        if side == 1:
            mv = best_move_c4(s, side, time_budget_s=CPU_MOVE_TIME, max_depth=12,
                              on_depth=_print_stats)
            print()  # newline to preserve final stats line
            print(f"AI (X) drops in col {mv}")
        else:
            legal = [c for c in range(W) if len(s.cols[c]) < H]
            print("Legal columns:", legal)
            mv = int(input("Your move (O): "))
            if mv not in legal:
                print("Illegal; try again.\n"); continue
        s = apply_move_c4(s, mv, side)
        print(s.pretty(), "\n")
        side = -side

    w = _winner(s)
    print("Result:", "X wins" if w == 1 else "O wins" if w == -1 else "Draw")

if __name__ == "__main__":
    play_human_vs_ai()
    # play_ai_vs_ai(n_games=1, time_budget_s=5.0, verbose=True)