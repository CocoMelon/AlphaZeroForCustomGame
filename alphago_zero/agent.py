"""Load a trained checkpoint and play as a time-budgeted AlphaGo Zero agent.

The agent decides each move with MCTS bounded by ``time_limit`` seconds
(default 0.2s). Each MCTS simulation needs one network forward pass, so:

* if a single forward pass already takes >= ``time_limit`` (model too slow to
  search within the budget), the agent falls back to **moving straight ahead**
  (along the current facing direction), or a random legal move if that is off
  the board;
* otherwise it runs MCTS for the full budget and plays the most-visited move.

Usage
-----
    python -m alphago_zero.agent --checkpoint checkpoints/iter_50.pt --render
    python -m alphago_zero.agent --checkpoint checkpoints/final.pt --time-limit 0.2 --device cuda

Or programmatically::

    from alphago_zero.agent import Agent
    agent = Agent("checkpoints/final.pt", device="cuda", time_limit=0.2)
    action = agent.choose_move(state)
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from .config import Config
from .mcts import MCTS
from .network import AlphaGoZeroNet
from .trail_territory import TrailTerritory
from .utils import resolve_device


class Agent:
    """A checkpoint-backed, time-budgeted game-playing agent."""

    def __init__(
        self,
        checkpoint_path: str,
        board_size: int = 41,
        action_size: int = 4,
        num_channels: int = 15,
        num_res_blocks: int = 10,
        num_filters: int = 128,
        value_hidden_size: int = 128,
        policy_head_type: str = "fc",
        device: str = "auto",
        time_limit: float = 0.2,
        c_puct: float = 5.0,
        temperature: float = 0.0,
    ):
        self.device = resolve_device(device)
        self.board_size = board_size
        self.num_channels = num_channels
        self.time_limit = time_limit
        self.temperature = temperature

        self.network = AlphaGoZeroNet(
            board_size=board_size,
            action_size=action_size,
            input_channels=num_channels,
            num_res_blocks=num_res_blocks,
            num_filters=num_filters,
            value_hidden_size=value_hidden_size,
            policy_head_type=policy_head_type,
        ).to(self.device)
        self.network.eval()

        self._load_checkpoint(checkpoint_path)
        self._warmup()

        cfg = Config()
        cfg.c_puct = c_puct
        cfg.dirichlet_alpha = 0.3
        cfg.dirichlet_epsilon = 0.25
        cfg.num_simulations = 1  # unused when a time_budget is passed
        self.mcts = MCTS(self.network, cfg, self.device)

    # --------------------------------------------------------------- loading
    def _load_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]  # full checkpoint
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint  # raw state_dict (best.pt / final.pt)
        else:
            raise RuntimeError(f"无法识别的 checkpoint 格式: {path}")
        try:
            self.network.load_state_dict(state_dict, strict=True)
        except RuntimeError as e:
            raise RuntimeError(
                f"checkpoint 与网络结构不匹配（请确认 num_res_blocks/num_filters/"
                f"value_hidden_size/policy_head_type 与训练时一致）: {e}"
            ) from e

    def _warmup(self) -> None:
        """A dummy forward pass so JIT/cuDNN warm-up doesn't eat the first move's budget."""
        with torch.no_grad():
            dummy = torch.zeros(1, self.num_channels, self.board_size, self.board_size, device=self.device)
            self.network(dummy)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    # -------------------------------------------------------------- decision
    def choose_move(self, state, time_limit: float = None) -> int:
        """Return the action to play from ``state`` within the time budget."""
        budget = self.time_limit if time_limit is None else time_limit

        # Time a single forward pass.
        t0 = time.time()
        self._evaluate(state)
        forward_time = time.time() - t0
        if forward_time >= budget:
            # Model too slow to search within the budget -> move straight ahead.
            return self._fallback_move(state)

        pi = self.mcts.search(state, temperature=self.temperature,
                              add_dirichlet=False, time_budget=budget)
        if pi is None:
            return self._fallback_move(state)
        return int(np.argmax(pi))

    def _evaluate(self, state):
        """One forward pass: return (masked policy probs, value) as numpy."""
        obs = state.get_observation()
        valid = state.get_valid_moves()
        x = torch.from_numpy(obs).unsqueeze(0).to(self.device)
        with torch.no_grad():
            log_policy, value = self.network(x)
        log_policy = log_policy.squeeze(0).cpu().numpy()
        probs = np.exp(log_policy - log_policy.max())
        probs = probs * valid
        total = probs.sum()
        if total <= 0.0:
            probs = valid.astype(np.float32)
            total = probs.sum()
        probs = probs / total
        return probs, float(value.item())

    def _fallback_move(self, state) -> int:
        valid = state.get_valid_moves()
        facing = state.current_facing()
        if facing is not None and valid[facing]:
            return int(facing)
        legal = np.flatnonzero(valid)
        return int(np.random.choice(legal)) if len(legal) else 0


def play_game(agent: Agent, state=None, render: bool = False):
    """Play a full game with ``agent`` on both sides. Returns ``(result, moves)``."""
    if state is None:
        state = TrailTerritory.initial_state()
    moves = 0
    while not state.is_terminal():
        action = agent.choose_move(state)
        state = state.step(action)
        moves += 1
        if render:
            print(state.render())
            print()
    return state.get_result(+1), moves


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="加载 checkpoint 作为时间预算下棋智能体")
    p.add_argument("--checkpoint", required=True,
                   help="checkpoint 路径（iter_*.pt / final_ckpt.pt / final.pt / best.pt）")
    p.add_argument("--time-limit", type=float, default=0.2, help="每步时间预算（秒，默认 0.2）")
    p.add_argument("--device", default="auto", help="auto / cpu / cuda")
    p.add_argument("--render", action="store_true", help="每步打印棋盘")
    p.add_argument("--max-rounds", type=int, default=600)
    p.add_argument("--num-res-blocks", type=int, default=10)
    p.add_argument("--num-filters", type=int, default=128)
    p.add_argument("--value-hidden", type=int, default=128)
    p.add_argument("--policy-head", default="fc", choices=["fc", "conv"])
    args = p.parse_args(argv)

    agent = Agent(
        checkpoint_path=args.checkpoint,
        device=args.device,
        time_limit=args.time_limit,
        num_res_blocks=args.num_res_blocks,
        num_filters=args.num_filters,
        value_hidden_size=args.value_hidden,
        policy_head_type=args.policy_head,
    )

    state = TrailTerritory(max_rounds=args.max_rounds)
    result, moves = play_game(agent, state, render=args.render)
    print(f"game over after {moves} moves | result for player +1 = {result}")


if __name__ == "__main__":
    main()
