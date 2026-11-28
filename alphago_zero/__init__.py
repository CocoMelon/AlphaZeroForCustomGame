"""AlphaGo Zero agent for a custom board game (41x41).

Public names are imported lazily (PEP 562 ``__getattr__``) so that running a
submodule directly with ``python -m alphago_zero.train`` does not trigger the
"found in sys.modules after import of package" warning.
"""
from __future__ import annotations

import importlib

__all__ = [
    "Config",
    "GameState",
    "MCTS",
    "TreeNode",
    "AlphaGoZeroNet",
    "ResidualBlock",
    "ReplayBuffer",
    "self_play",
    "play_match",
    "train",
]

_LAZY = {
    "Config": ("alphago_zero.config", "Config"),
    "GameState": ("alphago_zero.game", "GameState"),
    "MCTS": ("alphago_zero.mcts", "MCTS"),
    "TreeNode": ("alphago_zero.mcts", "TreeNode"),
    "AlphaGoZeroNet": ("alphago_zero.network", "AlphaGoZeroNet"),
    "ResidualBlock": ("alphago_zero.network", "ResidualBlock"),
    "ReplayBuffer": ("alphago_zero.replay_buffer", "ReplayBuffer"),
    "self_play": ("alphago_zero.self_play", "self_play"),
    "play_match": ("alphago_zero.self_play", "play_match"),
    "train": ("alphago_zero.train", "train"),
}


def __getattr__(name):
    try:
        module_name, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    module = importlib.import_module(module_name)
    value = getattr(module, attr)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(__all__) | set(_LAZY))
