"""Small utilities shared across the pipeline."""
from __future__ import annotations

import importlib
from typing import List, Tuple

import numpy as np
import torch


# --------------------------------------------------------------------------- #
# Board symmetries (data augmentation)
# --------------------------------------------------------------------------- #
def transform_plane(x: np.ndarray, sym: int) -> np.ndarray:
    """Apply one of the 8 dihedral symmetries of a square to a 2D array.

    ``sym`` indexes the dihedral group D4:
        0 identity, 1 rot90, 2 rot180, 3 rot270,
        4 flip left-right, 5 flip up-down, 6 transpose, 7 anti-transpose.
    """
    if sym == 0:
        return x
    if sym == 1:
        return np.rot90(x, 1)
    if sym == 2:
        return np.rot90(x, 2)
    if sym == 3:
        return np.rot90(x, 3)
    if sym == 4:
        return np.fliplr(x)
    if sym == 5:
        return np.flipud(x)
    if sym == 6:
        return x.T
    if sym == 7:
        return np.rot90(x, 2).T  # anti-transpose (reflection across the anti-diagonal)
    raise ValueError(f"unknown symmetry index: {sym}")


def dihedral_transforms(
    observation: np.ndarray, pi: np.ndarray, board_size: int
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return all 8 dihedral transforms of ``(observation, pi)``.

    ``observation`` has shape ``(C, N, N)``. ``pi`` has shape ``(action_size,)``
    where the first ``N * N`` entries index board cells in row-major order and
    any trailing entries (e.g. a pass move) are treated as symmetric.
    """
    n = board_size
    result: List[Tuple[np.ndarray, np.ndarray]] = []
    for sym in range(8):
        obs2 = np.stack(
            [transform_plane(observation[c], sym) for c in range(observation.shape[0])],
            axis=0,
        )
        pi2 = pi.copy()
        cells = pi[: n * n].reshape(n, n)
        pi2[: n * n] = transform_plane(cells, sym).reshape(-1)
        result.append((obs2, pi2))
    return result


# --------------------------------------------------------------------------- #
# Environment / reflection helpers
# --------------------------------------------------------------------------- #
def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is not available (no GPU driver, or this is a "
            "CPU-only torch build). Use --device cpu, or install a CUDA build of torch."
        )
    return torch.device(device)


def load_class(path: str) -> type:
    """Load a class from a dotted path such as ``pkg.module.ClassName``."""
    module_path, _, class_name = path.rpartition(".")
    if not module_path:
        raise ValueError(f"invalid class path: {path!r}")
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def load_config(module_path: str):
    """Import a module and call its ``get_config()`` factory."""
    module = importlib.import_module(module_path)
    factory = getattr(module, "get_config", None)
    if factory is None:
        raise ValueError(f"{module_path!r} must define a get_config() function")
    return factory()
