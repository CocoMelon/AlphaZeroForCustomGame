"""A "trail-territory" game (轨迹领地) built on the abstract :class:`GameState`.

Rules (as specified by the user)
--------------------------------
* Two players, **red (+1)** and **blue (-1)**, each spawn at a fixed cell on a
  41x41 board and alternate turns.
* Every player has an orientation: up / down / left / right.
* On its turn a player moves one cell in one of the *three* directions that are
  not "behind" its current orientation (i.e. any direction except the opposite
  of its facing). Its facing becomes the direction it moved, and the cell it
  left behind turns into a **trail**.
* When a player's trail (together with its head) encloses a closed region, that
  region -- including the enclosing ring of trail -- becomes that player's
  **territory**, and the trail that formed it disappears. Obstacles inside the
  region are never claimed. A player may enter and re-claim the opponent's
  territory.
* Moving into an obstacle cell or a trail cell makes the mover die: it respawns
  at its spawn cell, clears all of its own trails, and simply continues on its
  next turn.
* Stepping onto the opponent's head is allowed: the opponent (the one stepped
  on) dies and respawns instead.
* The game ends after ``max_rounds`` turns (default 600); the player with more
  territory wins.

Implementation notes / interpretations
--------------------------------------
* A loop is detected with a flood fill: walls = obstacles + all trails + both
  heads. A non-wall cell unreachable from the board border is "enclosed". An
  enclosed region is claimed whenever the mover's trail/head touches its
  boundary (obstacles may sit inside or on the boundary but are never claimed).
  The head acts as the final "cap" of the loop, which is why a loop closes
  without the mover stepping onto its own trail (that would instead be death).
* Actions are the 4 absolute directions (0=up, 1=down, 2=left, 3=right); the
  "behind" direction and out-of-bounds moves are masked as illegal each turn.
* The observation is always from the perspective of the player to move.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, List, Tuple

import numpy as np

from .game import GameState
from .utils import transform_plane

# --------------------------------------------------------------------------- #
# Directions
# --------------------------------------------------------------------------- #
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]   # (dr, dc) for up/down/left/right
OPPOSITE = {UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}

# Number of feature planes in an observation (see ``get_observation``).
NUM_CHANNELS = 15

# Direction permutation induced by each of the 8 dihedral symmetries (same
# indexing as ``utils.transform_plane``). ``DIR_PERMS[s][d]`` is the direction
# that absolute direction ``d`` maps to under symmetry ``s``.
DIR_PERMS = [
    [0, 1, 2, 3],  # identity
    [2, 3, 1, 0],  # rot90
    [1, 0, 3, 2],  # rot180
    [3, 2, 0, 1],  # rot270
    [0, 1, 3, 2],  # flip left-right
    [1, 0, 2, 3],  # flip up-down
    [2, 3, 0, 1],  # transpose
    [3, 2, 1, 0],  # anti-transpose
]


def default_obstacles() -> FrozenSet[Tuple[int, int]]:
    """A fixed, 180-degree-symmetric obstacle layout for the 41x41 board."""
    blocks = [
        (7, 7), (7, 8), (8, 7), (8, 8),            # upper-left 2x2 block
        (7, 32), (7, 33), (8, 32), (8, 33),        # upper-right 2x2 block
        (14, 18), (14, 19), (15, 18), (15, 19),    # upper-center block
        (20, 20), (20, 21), (21, 20), (21, 21),    # center 2x2 block
    ]
    cells = set()
    for (r, c) in blocks:
        cells.add((r, c))
        cells.add((40 - r, 40 - c))  # 180-degree rotation (red <-> blue symmetry)
    return frozenset(cells)


def get_config():
    """A ready-to-use :class:`Config` for training on this game.

    Uses the ``"fc"`` policy head (the original AlphaGo Zero head) because the
    action space is 4 directions, not board cells -- and with ``action_size=4``
    that head is tiny anyway (~13K params on a 41x41 board).
    """
    from .config import Config

    cfg = Config()
    cfg.policy_head_type = "fc"
    return cfg


def _permute(perm: List[int], arr: np.ndarray) -> np.ndarray:
    """Reindex ``arr`` along axis 0 so ``out[perm[i]] = arr[i]``."""
    out = np.empty_like(arr)
    out[perm] = arr
    return out


class TrailTerritory(GameState):
    """Concrete trail-territory game state."""

    def __init__(
        self,
        board_size: int = 41,
        red_spawn: Tuple[int, int] = (10, 20),
        blue_spawn: Tuple[int, int] = (30, 20),
        red_facing: int = DOWN,
        blue_facing: int = UP,
        obstacles=None,
        max_rounds: int = 600,
    ):
        self._board_size = board_size
        self._obstacle = np.zeros((board_size, board_size), dtype=bool)
        for (r, c) in (default_obstacles() if obstacles is None else obstacles):
            self._obstacle[r, c] = True

        self._territory = np.zeros((board_size, board_size), dtype=np.int8)
        self._trail = np.zeros((board_size, board_size), dtype=np.int8)

        self._spawn: Dict[int, Tuple[int, int]] = {+1: red_spawn, -1: blue_spawn}
        self._init_facing: Dict[int, int] = {+1: red_facing, -1: blue_facing}
        self._pos: Dict[int, Tuple[int, int]] = dict(self._spawn)
        self._facing: Dict[int, int] = dict(self._init_facing)

        # Territory starts as each player's spawn cell.
        self._territory[red_spawn] = +1
        self._territory[blue_spawn] = -1

        self._player = +1
        self._move_count = 0
        self._max_rounds = max_rounds

    # --------------------------------------------------------------- geometry
    @property
    def board_size(self) -> int:
        return self._board_size

    @property
    def action_size(self) -> int:
        return 4

    @property
    def num_channels(self) -> int:
        return NUM_CHANNELS

    # ------------------------------------------------------ state construction
    @staticmethod
    def initial_state() -> "TrailTerritory":
        return TrailTerritory()

    def clone(self) -> "TrailTerritory":
        s = TrailTerritory.__new__(TrailTerritory)
        s._board_size = self._board_size
        s._obstacle = self._obstacle  # immutable, shared
        s._territory = self._territory.copy()
        s._trail = self._trail.copy()
        s._spawn = dict(self._spawn)
        s._init_facing = dict(self._init_facing)
        s._pos = dict(self._pos)
        s._facing = dict(self._facing)
        s._player = self._player
        s._move_count = self._move_count
        s._max_rounds = self._max_rounds
        return s

    # ------------------------------------------------------ observation/dynamics
    def current_player(self) -> int:
        return self._player

    def current_facing(self) -> int:
        """Facing direction of the player to move (0=up, 1=down, 2=left, 3=right)."""
        return self._facing[self._player]

    def get_observation(self) -> np.ndarray:
        """Return ``(15, N, N)`` float32 planes from the mover's perspective.

        Channels: 0 my territory, 1 opp territory, 2 my trail, 3 opp trail,
        4 my head, 5 opp head, 6 obstacle, 7-10 my facing one-hot,
        11-14 opp facing one-hot.
        """
        me, opp = self._player, -self._player
        n = self._board_size
        obs = np.zeros((NUM_CHANNELS, n, n), dtype=np.float32)
        obs[0] = (self._territory == me)
        obs[1] = (self._territory == opp)
        obs[2] = (self._trail == me)
        obs[3] = (self._trail == opp)
        obs[4][self._pos[me]] = 1.0
        obs[5][self._pos[opp]] = 1.0
        obs[6] = self._obstacle
        obs[7 + self._facing[me]] = 1.0
        obs[11 + self._facing[opp]] = 1.0
        return obs

    def get_valid_moves(self) -> np.ndarray:
        """Legal = the 3 non-behind directions that stay in bounds.

        Moving into an obstacle / trail / opponent head is still a *legal*
        action -- it just results in death.
        """
        valid = np.zeros(4, dtype=bool)
        r, c = self._pos[self._player]
        behind = OPPOSITE[self._facing[self._player]]
        for d in range(4):
            if d == behind:
                continue
            dr, dc = DIRS[d]
            nr, nc = r + dr, c + dc
            if 0 <= nr < self._board_size and 0 <= nc < self._board_size:
                valid[d] = True
        return valid

    def step(self, action: int) -> "TrailTerritory":
        s = self.clone()
        s._apply_move(int(action))
        return s

    # ------------------------------------------------------------ termination
    def is_terminal(self) -> bool:
        return self._move_count >= self._max_rounds

    def get_result(self, player: int) -> float:
        red = int((self._territory == +1).sum())
        blue = int((self._territory == -1).sum())
        if red == blue:
            return 0.0
        winner = +1 if red > blue else -1
        return 1.0 if winner == player else -1.0

    # ------------------------------------------------------ data augmentation
    def get_symmetries(self, observation, pi):
        """8 dihedral symmetries: transform spatial planes, permute facing/pi."""
        result: List[Tuple[np.ndarray, np.ndarray]] = []
        for sym in range(8):
            new_obs = np.empty_like(observation)
            for c in range(7):  # spatial channels 0..6
                new_obs[c] = transform_plane(observation[c], sym)
            perm = DIR_PERMS[sym]
            new_obs[7:11] = _permute(perm, observation[7:11])    # my facing
            new_obs[11:15] = _permute(perm, observation[11:15])  # opp facing
            new_pi = _permute(perm, pi)
            result.append((new_obs, new_pi))
        return result

    # ------------------------------------------------------------------ move
    def _apply_move(self, action: int) -> None:
        p, opp = self._player, -self._player
        r, c = self._pos[p]
        behind = OPPOSITE[self._facing[p]]
        dr, dc = DIRS[action]
        nr, nc = r + dr, c + dc

        # Illegal (behind / off-board): treat as a no-op skip.
        if action == behind or not (0 <= nr < self._board_size and 0 <= nc < self._board_size):
            self._move_count += 1
            self._player = opp
            return

        # Death: obstacle or any trail (the opponent's head is now steppable).
        if self._obstacle[nr, nc] or self._trail[nr, nc] != 0:
            self._pos[p] = self._spawn[p]
            self._facing[p] = self._init_facing[p]
            self._trail[self._trail == p] = 0
        else:
            # Normal move: leave a trail, advance, maybe close a loop.
            self._trail[r, c] = p
            if (nr, nc) == self._pos[opp]:
                # Stepping on the opponent's head kills the opponent.
                self._pos[opp] = self._spawn[opp]
                self._facing[opp] = self._init_facing[opp]
                self._trail[self._trail == opp] = 0
            self._pos[p] = (nr, nc)
            self._facing[p] = action
            self._apply_territory(p, prev=(r, c))

        self._move_count += 1
        self._player = opp

    # -------------------------------------------------------------- territory
    def _apply_territory(self, p: int, prev: Tuple[int, int]) -> None:
        """Detect and claim regions newly enclosed by player ``p``'s trail.

        Cheap pre-filter first: a loop can only close if the head is 4-adjacent
        to its own trail somewhere other than the cell it just left.
        """
        hr, hc = self._pos[p]
        potential = False
        for dr, dc in DIRS:
            nr, nc = hr + dr, hc + dc
            if (nr, nc) == prev:
                continue
            if 0 <= nr < self._board_size and 0 <= nc < self._board_size and self._trail[nr, nc] == p:
                potential = True
                break
        if not potential:
            return

        wall = self._wall_grid()
        outside = self._flood_outside(wall)
        enclosed = (~wall) & (~outside)
        if not enclosed.any():
            return

        labels = self._label_components(enclosed)
        trail_remove = np.zeros((self._board_size, self._board_size), dtype=bool)
        claimed = False
        for lab in range(1, int(labels.max()) + 1):
            comp = labels == lab
            boundary = self._boundary_cells(comp, wall)
            if not boundary:
                continue
            # Claim if the mover's trail (or head) touches this region's boundary.
            touches_mine = any(
                self._trail[br, bc] == p or (br, bc) == (hr, hc)
                for (br, bc) in boundary
            )
            if touches_mine:
                self._territory[comp] = p
                claimed = True
                for (br, bc) in boundary:
                    if self._trail[br, bc] == p:
                        trail_remove[br, bc] = True
        if claimed:
            self._trail[trail_remove] = 0

    def _wall_grid(self) -> np.ndarray:
        wall = self._obstacle.copy()
        wall |= (self._trail != 0)
        for pl in (+1, -1):
            wall[self._pos[pl]] = True
        return wall

    def _flood_outside(self, wall: np.ndarray) -> np.ndarray:
        """Boolean mask of cells reachable from the border without crossing walls."""
        n = self._board_size
        outside = np.zeros((n, n), dtype=bool)
        outside[0, :] = ~wall[0, :]
        outside[-1, :] = ~wall[-1, :]
        outside[:, 0] = ~wall[:, 0]
        outside[:, -1] = ~wall[:, -1]
        while True:
            grow = np.zeros((n, n), dtype=bool)
            grow[1:, :] |= outside[:-1, :]
            grow[:-1, :] |= outside[1:, :]
            grow[:, 1:] |= outside[:, :-1]
            grow[:, :-1] |= outside[:, 1:]
            new_outside = outside | (grow & ~wall)
            if np.array_equal(new_outside, outside):
                return outside
            outside = new_outside

    def _label_components(self, mask: np.ndarray) -> np.ndarray:
        n = self._board_size
        labels = np.zeros((n, n), dtype=np.int32)
        current = 0
        for r, c in np.argwhere(mask):
            r, c = int(r), int(c)
            if labels[r, c] != 0:
                continue
            current += 1
            labels[r, c] = current
            stack = [r * n + c]
            while stack:
                idx = stack.pop()
                rr, cc = divmod(idx, n)
                for dr, dc in DIRS:
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < n and 0 <= nc < n and mask[nr, nc] and labels[nr, nc] == 0:
                        labels[nr, nc] = current
                        stack.append(nr * n + nc)
        return labels

    def _boundary_cells(self, comp: np.ndarray, wall: np.ndarray):
        n = self._board_size
        boundary = set()
        for r, c in np.argwhere(comp):
            r, c = int(r), int(c)
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n and wall[nr, nc]:
                    boundary.add((nr, nc))
        return boundary

    # ------------------------------------------------------------------ debug
    def render(self) -> str:
        """ASCII rendering (for debugging / small boards)."""
        rows = []
        for r in range(self._board_size):
            line = []
            for c in range(self._board_size):
                if (r, c) == self._pos[+1]:
                    ch = "R"
                elif (r, c) == self._pos[-1]:
                    ch = "B"
                elif self._trail[r, c] == +1:
                    ch = "r"
                elif self._trail[r, c] == -1:
                    ch = "b"
                elif self._territory[r, c] == +1:
                    ch = "X"
                elif self._territory[r, c] == -1:
                    ch = "O"
                elif self._obstacle[r, c]:
                    ch = "#"
                else:
                    ch = "."
                line.append(ch)
            rows.append("".join(line))
        return "\n".join(rows)
