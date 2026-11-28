"""ResNet trunk + policy/value heads (the AlphaGo Zero architecture).

The network mirrors the one described in Silver et al. (2017), "Mastering the
game of Go without human knowledge":

* an initial 3x3 convolution projecting the input planes to ``num_filters``,
* a stack of residual blocks (3x3 conv -> BN -> ReLU -> 3x3 conv -> BN + skip),
* a **policy head** producing a probability distribution over all actions,
* a **value head** producing a scalar in ``(-1, 1)`` via ``tanh``.

Only the board geometry and the number of input planes are configurable; the
custom game decides those, while this file stays game-agnostic.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """One residual block used in the AlphaGo Zero trunk.

    conv3x3 -> BN -> ReLU -> conv3x3 -> BN, then ReLU(x + shortcut).
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)


class AlphaGoZeroNet(nn.Module):
    """Dual-head AlphaGo Zero network.

    Input  : ``(batch, num_channels, board_size, board_size)``
    Output : ``(log_policy, value)``
        * ``log_policy`` — log-softmax of the raw policy logits, shape
          ``(batch, action_size)`` (used both for cross-entropy training and
          for recovering probabilities in MCTS).
        * ``value`` — ``tanh`` output in ``(-1, 1)``, shape ``(batch, 1)``,
          the expected outcome for the player to move.
    """

    def __init__(
        self,
        board_size: int,
        action_size: int,
        input_channels: int,
        num_res_blocks: int = 19,
        num_filters: int = 256,
        value_hidden_size: int = 256,
        policy_head_type: str = "fc",
    ):
        super().__init__()
        self.board_size = board_size
        self.action_size = action_size
        if policy_head_type not in ("fc", "conv"):
            raise ValueError(f"unknown policy_head_type: {policy_head_type!r}")
        if policy_head_type == "conv" and action_size < board_size * board_size:
            raise ValueError(
                "policy_head_type='conv' emits one logit per board cell and "
                "requires action_size >= board_size**2. Games whose actions are "
                "not board cells (e.g. a 4-direction action space) should use "
                "policy_head_type='fc'."
            )
        self.policy_head_type = policy_head_type

        # Input projection.
        self.conv_input = nn.Conv2d(input_channels, num_filters, kernel_size=3, padding=1, bias=False)
        self.bn_input = nn.BatchNorm2d(num_filters)

        # Residual trunk.
        self.res_blocks = nn.ModuleList(
            [ResidualBlock(num_filters) for _ in range(num_res_blocks)]
        )

        # Policy head.
        if policy_head_type == "fc":
            # Original AlphaGo Zero head: 1x1 conv -> 2 planes -> FC to logits.
            self.policy_conv = nn.Conv2d(num_filters, 2, kernel_size=1, bias=False)
            self.policy_bn = nn.BatchNorm2d(2)
            self.policy_fc = nn.Linear(2 * board_size * board_size, action_size)
        else:  # "conv"
            # Lightweight head: 1x1 conv -> one logit per cell (row-major).
            # Any extra actions beyond board_size**2 (e.g. a pass move) are
            # emitted by a tiny MLP over a global-average-pooled feature. This
            # drops the O(board_size**2 * action_size) FC, the main cost on a
            # 41x41 board.
            self.policy_conv = nn.Conv2d(num_filters, 1, kernel_size=1, bias=False)
            self.policy_bn = nn.BatchNorm2d(1)
            extra_actions = action_size - board_size * board_size
            self.policy_extra_fc = nn.Linear(num_filters, extra_actions) if extra_actions > 0 else None

        # Value head: 1x1 conv -> 1 plane -> FC -> FC -> tanh.
        self.value_conv = nn.Conv2d(num_filters, 1, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(board_size * board_size, value_hidden_size)
        self.value_fc2 = nn.Linear(value_hidden_size, 1)

    def forward(self, x: torch.Tensor):
        x = F.relu(self.bn_input(self.conv_input(x)))
        for block in self.res_blocks:
            x = block(x)

        # Policy head.
        if self.policy_head_type == "fc":
            p = F.relu(self.policy_bn(self.policy_conv(x)))
            p = p.reshape(p.size(0), -1)
            logits = self.policy_fc(p)
        else:  # "conv"
            p = self.policy_bn(self.policy_conv(x))          # (B, 1, N, N)
            cell_logits = p.reshape(p.size(0), -1)           # (B, N*N), row-major
            if self.policy_extra_fc is not None:
                gap = x.mean(dim=(2, 3))                     # (B, num_filters)
                extra_logits = self.policy_extra_fc(gap)     # (B, extra_actions)
                logits = torch.cat([cell_logits, extra_logits], dim=1)
            else:
                logits = cell_logits
        log_policy = F.log_softmax(logits, dim=1)

        # Value head.
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.reshape(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))

        return log_policy, value
