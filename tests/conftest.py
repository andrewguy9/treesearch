"""Shared test configuration — adds examples/ to sys.path for all test modules."""

import sys
import os

# Make examples/ importable (e.g. nim, tictactoe, connect4)
_examples_dir = os.path.join(os.path.dirname(__file__), os.pardir, "examples")
if _examples_dir not in sys.path:
    sys.path.insert(0, _examples_dir)
