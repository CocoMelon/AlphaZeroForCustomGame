"""Self-play: generate training examples by playing games against the network."""
from __future__ import annotations

import time

import numpy as np

from .mcts import MCTS


def self_play(network, game_cls, config, device: str = "cpu"):
    """Play one game and return a list of ``(observation, pi, z)`` examples.

    ``pi`` is the MCTS visit-count distribution (the improved policy target)
    and ``z`` is the actual game outcome from the perspective of the player to
    move at that state.
    """
    state = game_cls.initial_state()
    mcts = MCTS(network, config, device)
    trajectory = []  # (observation, pi, player)
    move_count = 0
    t0 = time.time()
    log_every = getattr(config, "move_log_interval", 0)

    while not state.is_terminal():
        temperature = 1.0 if move_count < config.temperature_threshold else 0.0
        pi = mcts.search(state, temperature=temperature, add_dirichlet=(temperature == 1.0))
        trajectory.append((state.get_observation(), pi, state.current_player()))

        action = int(np.random.choice(state.action_size, p=pi))
        state = state.step(action)
        move_count += 1
        if log_every and move_count % log_every == 0:
            print(f"    [self-play] move {move_count} | {time.time() - t0:.1f}s", flush=True)

    examples = []
    for observation, pi, player in trajectory:
        z = state.get_result(player)
        examples.append((observation, pi, z))
    return examples


def play_match(network_a, network_b, game_cls, config, device: str = "cpu") -> float:
    """Play one evaluation game between two networks.

    ``network_a`` plays the ``+1`` side, ``network_b`` the ``-1`` side.
    Returns ``+1`` if ``network_a`` wins, ``-1`` if it loses, ``0`` for a draw.
    """
    state = game_cls.initial_state()
    mcts_a = MCTS(network_a, config, device, num_simulations=config.num_simulations_eval)
    mcts_b = MCTS(network_b, config, device, num_simulations=config.num_simulations_eval)

    while not state.is_terminal():
        player = state.current_player()
        mcts = mcts_a if player == 1 else mcts_b
        pi = mcts.search(state, temperature=0.0, add_dirichlet=False)
        action = int(np.random.choice(state.action_size, p=pi))
        state = state.step(action)

    return float(state.get_result(1))
