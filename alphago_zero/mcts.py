"""Monte Carlo Tree Search, following the AlphaGo Zero formulation.

Each search starts from a root state and runs ``num_simulations`` simulations.
A simulation descends the tree with the PUCT rule, expands + evaluates the
reached leaf with the neural network, then backs the value up. Finally the
visit-count distribution at the root is converted into action probabilities.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch


class TreeNode:
    """A node in the search tree.

    The prior ``P`` and statistics ``N`` / ``W`` / ``Q`` are stored on the
    edge that leads *to* this node (i.e. they describe the action taken by the
    parent that reached it).
    """

    __slots__ = ("parent", "action", "player", "children", "N", "W", "Q", "P")

    def __init__(self, parent: "TreeNode" = None, action: int = None, player: int = 1, P: float = 1.0):
        self.parent = parent
        self.action = action          # action that led from ``parent`` to this node
        self.player = player          # player to move at this node
        self.children = {}            # action -> TreeNode
        self.N = 0                    # visit count
        self.W = 0.0                  # total action value
        self.Q = 0.0                  # mean action value (W / N)
        self.P = P                    # prior probability from the policy head

    def is_leaf(self) -> bool:
        return not self.children

    def is_root(self) -> bool:
        return self.parent is None


class MCTS:
    """Monte Carlo Tree Search driven by a dual-head network."""

    def __init__(self, network, config, device: str = "cpu", num_simulations: int = None):
        self.network = network
        self.config = config
        self.device = device
        self.num_simulations = (
            num_simulations if num_simulations is not None else config.num_simulations
        )
        self.network.eval()

    # ------------------------------------------------------------------ API
    def search(self, root_state, temperature: float = 1.0, add_dirichlet: bool = True,
               time_budget: float = None) -> np.ndarray:
        """Run MCTS from ``root_state`` and return the move-probability vector.

        ``temperature`` = 1 samples proportional to visit counts, while
        ``temperature`` = 0 returns a one-hot vector at the most-visited move.

        If ``time_budget`` (seconds) is given, run simulations until the budget
        is exhausted instead of a fixed ``num_simulations``. Returns ``None``
        if not even one simulation could be completed within the budget.
        """
        root = TreeNode(player=root_state.current_player())
        start = time.time()
        done = 0

        while True:
            node = root
            state = root_state.clone()

            # -- Selection --------------------------------------------------
            while not node.is_leaf():
                node = self._select(node)
                state = state.step(node.action)

            # -- Expansion & evaluation --------------------------------------
            if state.is_terminal():
                value = state.get_result(node.player)
            else:
                value = self._expand(node, state, add_dirichlet)

            # -- Backup ------------------------------------------------------
            self._backup(node, value)
            done += 1

            if time_budget is not None:
                if time.time() - start >= time_budget:
                    break
            elif done >= self.num_simulations:
                break

        if done == 0:
            return None
        return self._action_probs(root, root_state.action_size, temperature)

    # -------------------------------------------------------------- internals
    def _select(self, node: TreeNode) -> TreeNode:
        """Pick the child maximizing ``Q + c_puct * P * sqrt(N_parent) / (1 + N_child)``."""
        best_action = None
        best_score = -math.inf
        sqrt_total = math.sqrt(max(node.N, 1))
        for action, child in node.children.items():
            u = self.config.c_puct * child.P * sqrt_total / (1.0 + child.N)
            score = child.Q + u
            if score > best_score:
                best_score = score
                best_action = action
        return node.children[best_action]

    def _expand(self, node: TreeNode, state, add_dirichlet: bool) -> float:
        """Evaluate the leaf with the network, add children, return the value."""
        observation = state.get_observation()
        valid = state.get_valid_moves()

        x = torch.from_numpy(observation).unsqueeze(0).to(self.device)
        with torch.no_grad():
            log_policy, value = self.network(x)
        log_policy = log_policy.squeeze(0).cpu().numpy()
        value = float(value.item())

        # Softmax, mask illegal moves, renormalize.
        probs = np.exp(log_policy - log_policy.max())
        probs = probs * valid
        total = probs.sum()
        if total <= 0.0:
            probs = valid.astype(np.float32)
            total = probs.sum()
        probs = probs / total

        for action in np.flatnonzero(valid):
            node.children[action] = TreeNode(
                parent=node, action=action, player=-node.player, P=probs[action]
            )

        # Dirichlet noise on the root only, to encourage exploration.
        if node.is_root() and add_dirichlet:
            actions = list(node.children.keys())
            noise = np.random.dirichlet([self.config.dirichlet_alpha] * len(actions))
            eps = self.config.dirichlet_epsilon
            for action, n in zip(actions, noise):
                child = node.children[action]
                child.P = (1.0 - eps) * child.P + eps * n

        return value

    @staticmethod
    def _backup(node: TreeNode, value: float) -> None:
        """Propagate ``value`` up, flipping sign at each level (zero-sum)."""
        while node is not None:
            node.N += 1
            node.W += value
            node.Q = node.W / node.N
            value = -value
            node = node.parent

    @staticmethod
    def _action_probs(root: TreeNode, action_size: int, temperature: float) -> np.ndarray:
        """Convert root visit counts into a probability vector over actions."""
        actions = list(root.children.keys())
        visits = np.array([root.children[a].N for a in actions], dtype=np.float32)

        if temperature == 0.0:
            probs = np.zeros_like(visits)
            probs[int(np.argmax(visits))] = 1.0
        else:
            visits = np.power(visits, 1.0 / temperature)
            probs = visits / visits.sum()

        pi = np.zeros(action_size, dtype=np.float32)
        pi[actions] = probs
        return pi
