from dataclasses import dataclass
import os
import sys
from typing import Any, Iterable, List

from treesearch import iterative_deepening

COINS = [1,5,10,25]

@dataclass(frozen=True)
class Purse:
    coins: List[int]

    def pretty(self):
        return f"{sorted(self.coins)} = {sum(self.coins)}"
    
def start_coins() -> Purse:
    return Purse(coins=[])

# Adapters for generic engine

def is_over_coins(goal: int):
    def _is_over(purse):
        return sum(purse.coins) > goal
    return _is_over

def is_correct_coins(goal: int):
    def is_correct(purse):
        return sum(purse.coins) == goal
    return is_correct

def is_terminal_coins(goal: int):
    def is_terminal(purse: Purse):
        return sum(purse.coins) >= goal
    return is_terminal

def get_evaluator_coins(goal: int):
    """
    Return an evaluator(state, side_to_move) suitable for negamax.
    - 'raw' is from a fixed maximizer POV (bigger is better).
    - We multiply by side_to_move so negamax’s sign flip is neutralized.
    """
    BIG = 10_000
    FEW_COIN_BONUS = 1_000  # tie-breaker on exact solutions
    def _evaluate(purse: Purse, side_to_move: int) -> float:
        total = sum(purse.coins)
        n = len(purse.coins)
        if total == goal:
            raw = BIG - FEW_COIN_BONUS * n
        elif total > goal:
            raw = -BIG - (total - goal)  # strongly punish overshoot
        else:
            # below goal: push toward higher amount, gently punish coins
            raw = 100 * total - 10 * n
        return side_to_move * float(raw)
    return _evaluate

def legal_moves_coins(goal: int):
    def _legal_moves(state: Purse, _: Any):
        return [coin for coin in COINS if sum(state.coins) + coin <= goal]
    return _legal_moves

def apply_move_coins(state: Purse, move: int, _: Any):
    new_coins = state.coins + [move]
    return Purse(coins=new_coins)

def key_purse(state: Purse, _: Any):
    """
    The key for the purse is the count of the number of each coin in the purse.
    """
    return tuple([state.coins.count(coin) for coin in COINS])

def order_moves_coins(s: Purse, moves: Iterable[int], _: Any) -> Iterable[int]:
    """
    Prefer to use larger coins.
    """
    return sorted(moves, reverse=True)

def best_move_coins(goal: int, state: Purse, side_to_move: int, *, max_depth: int = 10, time_budget_s: float | None = 1.0) -> int:
    evaluator = get_evaluator_coins(goal=goal)
    terminal = is_terminal_coins(goal=goal)
    legal = legal_moves_coins(goal)
    score, mv = iterative_deepening(
        state, max_depth=max_depth, side_to_move=side_to_move,
        legal_moves=legal,
        apply_move=apply_move_coins,
        is_terminal=terminal,
        evaluate=evaluator,
        key=key_purse,
        order_moves=order_moves_coins,
        time_budget_s=time_budget_s,
    )
    if mv is None:
        if terminal(state):
            raise ValueError("Terminal position; no legal moves.")
        # Fallback: pick best among shallow legal moves
        lm = list(legal(state, side_to_move))
        if not lm:
            raise ValueError("No legal moves.")
        return lm[0]
    return mv

def play_coins(
        goal: int,
        time_budget_s: float=0.5,
        max_depth: int = 10) -> Purse:
    state = start_coins()
    while not is_terminal_coins(goal)(state):
        move = best_move_coins(goal, state, side_to_move=1, max_depth=max_depth, time_budget_s=time_budget_s)
        state = apply_move_coins(state, move, 0)
        print(key_purse(state, 0), sum(state.coins))
    return state

def coins_main():
    goal = int(sys.argv[1])
    print(f"Goal: {goal}")
    play_coins(goal, time_budget_s=10)


if __name__ == "__main__":
    coins_main()