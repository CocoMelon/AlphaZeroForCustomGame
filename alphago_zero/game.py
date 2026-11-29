"""Abstract interface for the board game the agent learns to play.

The whole pipeline (MCTS + self-play + neural network) only ever talks to the
game through :class:`GameState`, so any two-player, zero-sum, perfect-
information board game can be plugged in by subclassing it and implementing the
abstract methods. The concrete game rules are deliberately **not** implemented
here.

Conventions
-----------
* Players are encoded as ``+1`` and ``-1``; they alternate every move.
* The observation returned by :meth:`get_observation` must be from the
  perspective of the player to move (e.g. "my pieces" vs "opponent pieces"),
  so the value head can always be read as the expected outcome for the side
  that is about to play.
* Actions are a single integer in ``[0, action_size)``.
* :meth:`get_result` returns ``+1`` if ``player`` wins, ``-1`` if they lose,
  and ``0`` for a draw.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np

from .utils import dihedral_transforms


class GameState(ABC):
    """Abstract state of a two-player, zero-sum, alternating-turn board game."""

    # ------------------------------------------------------------- geometry
    @property
    @abstractmethod
    def board_size(self) -> int:
        """Size ``N`` of the ``N x N`` board (here: 41)."""

    @property
    @abstractmethod
    def action_size(self) -> int:
        """Total number of distinct action indices (``>= board_size**2``)."""

    @property
    @abstractmethod
    def num_channels(self) -> int:
        """Number of feature planes in one observation."""

    # -------------------------------------------------- state construction
    @staticmethod
    @abstractmethod
    def initial_state() -> "GameState":
        """Return the initial game state."""

    @abstractmethod
    def clone(self) -> "GameState":
        """Return an independent copy of this state."""

    # ------------------------------------------------ observation / dynamics
    @abstractmethod
    def current_player(self) -> int:
        """Return ``+1`` or ``-1``: the player whose turn it is."""

    def current_facing(self):
        """Optional: facing direction of the player to move.

        Returns ``None`` if the game has no notion of "facing". Games with a
        facing direction (e.g. the trail-territory game) should override this;
        agents use it to implement a "move straight ahead" fallback.
        """
        return None

    @abstractmethod
    def get_observation(self) -> np.ndarray:
        """Return feature planes of shape ``(num_channels, board_size, board_size)``.

        Must be a float32 array from the perspective of :meth:`current_player`.
        """

    @abstractmethod
    def get_valid_moves(self) -> np.ndarray:
        """Return a boolean mask of shape ``(action_size,)`` (``True`` = legal)."""

    @abstractmethod
    def step(self, action: int) -> "GameState":
        """Return the state produced by applying ``action`` (does not mutate)."""

    # ------------------------------------------------------------ termination
    @abstractmethod
    def is_terminal(self) -> bool:
        """Whether the game is over."""

    @abstractmethod
    def get_result(self, player: int) -> float:
        """Outcome for ``player``: ``+1`` win, ``-1`` loss, ``0`` draw."""

    # ----------------------------------------------------- data augmentation
    def get_symmetries(
        self, observation: np.ndarray, pi: np.ndarray
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Return all ``(observation, pi)`` pairs equivalent by board symmetry.

        The default applies the 8 dihedral symmetries of a square board,
        assuming the first ``board_size**2`` actions index the cells in
        row-major order and any extra actions (e.g. a pass move) are trailing
        and symmetric. Games with different geometry or action semantics should
        override this method.
        """
        return dihedral_transforms(observation, pi, self.board_size)
