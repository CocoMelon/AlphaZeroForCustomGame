"""Training loop: self-play -> store -> train -> evaluate -> repeat."""
from __future__ import annotations

import argparse
import copy
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import MultiStepLR

from .config import Config
from .network import AlphaGoZeroNet
from .replay_buffer import ReplayBuffer
from .self_play import play_match, self_play
from .utils import load_class, load_config, resolve_device


def _log(msg: str) -> None:
    print(msg, flush=True)


def train_step(network, optimizer, batch, device):
    """One gradient step on a ``(obs, pi, z)`` batch. Returns the three losses."""
    obs, pi, z = batch
    obs = torch.from_numpy(obs).to(device)
    pi = torch.from_numpy(pi).to(device)
    z = torch.from_numpy(z).to(device)

    optimizer.zero_grad()
    log_policy, value = network(obs)

    # Policy loss: cross entropy between the MCTS policy pi and the network.
    policy_loss = -(pi * log_policy).sum(dim=1).mean()
    # Value loss: squared error between the outcome z and the tanh value head.
    value_loss = F.mse_loss(value.squeeze(-1), z)
    loss = policy_loss + value_loss

    loss.backward()
    optimizer.step()
    return loss.item(), policy_loss.item(), value_loss.item()


def _param_count(model) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- #
# Checkpoint helpers (save / load / find-latest)
# --------------------------------------------------------------------------- #
def _save_checkpoint(path, iteration, network, optimizer, scheduler, best_network):
    """Save a full, resumable checkpoint (model + optimizer + scheduler + best)."""
    torch.save(
        {
            "format": "alphago_zero_v1",
            "iteration": iteration,
            "model_state_dict": network.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_state_dict": best_network.state_dict(),
        },
        path,
    )


def _load_checkpoint(path, network, optimizer, scheduler, best_network, device):
    """Load a full checkpoint into the given objects; return the next iteration."""
    checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise RuntimeError(
            f"{path} 不是可续训的 checkpoint（缺少 model_state_dict）。"
            f"请用 iter_*.pt / final_ckpt.pt 这类完整检查点续训。"
        )
    network.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if "best_state_dict" in checkpoint:
        best_network.load_state_dict(checkpoint["best_state_dict"])
    return checkpoint.get("iteration", 0) + 1


def _find_latest_checkpoint(checkpoint_dir):
    """Return the path of the newest ``iter_*.pt`` in ``checkpoint_dir`` (or None)."""
    if not os.path.isdir(checkpoint_dir):
        return None
    candidates = [f for f in os.listdir(checkpoint_dir) if f.startswith("iter_") and f.endswith(".pt")]
    if not candidates:
        return None

    def key(name: str) -> int:
        try:
            return int(name[len("iter_"): -len(".pt")])
        except ValueError:
            return -1

    candidates.sort(key=key)
    return os.path.join(checkpoint_dir, candidates[-1])


def train(game_cls, config, resume_path=None):
    """Run the full AlphaGo Zero training loop for ``game_cls``.

    ``resume_path``:
        * ``None``      — fresh start;
        * ``"auto"``    — resume from the newest ``iter_*.pt`` in ``checkpoint_dir``;
        * a path        — resume from that checkpoint.

    Resuming requires the same network architecture (num_res_blocks /
    num_filters / value_hidden_size / policy_head_type). The replay buffer is
    not saved; it refills during the first resumed iteration.
    """
    device = resolve_device(config.device)
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    initial = game_cls.initial_state()
    board_size = initial.board_size
    action_size = initial.action_size
    input_channels = initial.num_channels

    network = AlphaGoZeroNet(
        board_size=board_size,
        action_size=action_size,
        input_channels=input_channels,
        num_res_blocks=config.num_res_blocks,
        num_filters=config.num_filters,
        value_hidden_size=config.value_hidden_size,
        policy_head_type=config.policy_head_type,
    ).to(device)

    optimizer = torch.optim.SGD(
        network.parameters(),
        lr=config.lr,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )
    scheduler = MultiStepLR(optimizer, milestones=config.lr_milestones, gamma=config.lr_gamma)

    buffer = ReplayBuffer(config.replay_buffer_size)
    best_network = copy.deepcopy(network)
    best_network.eval()

    # ------------------------------------------------------------ resume
    start_iteration = 1
    resume_info = "fresh start"
    if resume_path == "auto":
        resume_path = _find_latest_checkpoint(config.checkpoint_dir)
        if resume_path is None:
            raise RuntimeError(f"未在 {config.checkpoint_dir} 找到可续训的 iter_*.pt 检查点")
    if resume_path is not None:
        start_iteration = _load_checkpoint(resume_path, network, optimizer, scheduler, best_network, device)
        resume_info = f"{resume_path} (continue from iter {start_iteration})"

    # ------------------------------------------------------------------ banner
    _log("=" * 62)
    _log(f"game           : {game_cls.__name__}")
    _log(f"device         : {device} (cuda available: {torch.cuda.is_available()})")
    _log(f"board          : {board_size}x{board_size} | action_size={action_size} | channels={input_channels}")
    _log(f"network        : {_param_count(network):,} params | {config.num_res_blocks} blocks x {config.num_filters} filters | policy_head={config.policy_head_type}")
    _log(f"self-play      : {config.num_self_play_games} games/iter, {config.num_simulations} sims/move")
    _log(f"training       : {config.train_steps_per_iteration} steps/iter, batch={config.batch_size}")
    _log(f"schedule       : {config.num_iterations} iterations | eval_games={config.eval_games} | save_interval={config.save_interval}")
    _log(f"checkpoint dir : {config.checkpoint_dir}")
    _log(f"resume         : {resume_info}")
    _log("=" * 62)

    for iteration in range(start_iteration, config.num_iterations + 1):
        # 1) Self-play.
        t0 = time.time()
        for game_idx in range(1, config.num_self_play_games + 1):
            tg = time.time()
            buffer.add_episode(self_play(network, game_cls, config, device))
            if config.game_log_interval and game_idx % config.game_log_interval == 0:
                _log(
                    f"  [self-play] game {game_idx}/{config.num_self_play_games} | "
                    f"{time.time() - tg:.1f}s (iter {time.time() - t0:.1f}s) | buffer {len(buffer)}"
                )
        sp_time = time.time() - t0

        # 2) Train.
        losses = []
        if len(buffer) >= config.min_buffer_size:
            torch.cuda.empty_cache()   # 释放自对弈阶段的临时显存，避免与训练大 batch 争抢
            network.train()
            for step in range(1, config.train_steps_per_iteration + 1):
                losses.append(train_step(network, optimizer, buffer.sample(config.batch_size), device))
                if config.train_log_interval and step % config.train_log_interval == 0:
                    m = np.mean(losses[-config.train_log_interval:], axis=0)
                    _log(
                        f"  [train] step {step}/{config.train_steps_per_iteration} | "
                        f"loss {m[0]:.4f} (pi {m[1]:.4f}, v {m[2]:.4f})"
                    )
            scheduler.step()
            network.eval()

        mean_loss = np.mean(losses, axis=0) if losses else (0.0, 0.0, 0.0)
        _log(
            f"[iter {iteration:3d}] self-play {sp_time:.1f}s | "
            f"loss {mean_loss[0]:.4f} (pi {mean_loss[1]:.4f}, v {mean_loss[2]:.4f}) | "
            f"buffer {len(buffer)}"
        )

        # 3) Evaluate against the current best network.
        if config.eval_games > 0 and iteration % config.eval_interval == 0:
            wins = 0
            for eg in range(1, config.eval_games + 1):
                wins += int(max(play_match(network, best_network, game_cls, config, device), 0.0))
                if config.eval_games <= 10 or eg % max(1, config.eval_games // 5) == 0:
                    _log(f"  [eval] game {eg}/{config.eval_games}")
            win_rate = wins / config.eval_games
            _log(f"         eval win-rate vs best: {win_rate:.2f}")
            if win_rate >= config.eval_win_rate_threshold:
                best_network = copy.deepcopy(network)
                best_network.eval()
                torch.save(network.state_dict(), config.best_model_path)
                _log(f"         new best network saved -> {config.best_model_path}")

        # 4) Periodic full checkpoint (resumable).
        if config.save_interval > 0 and iteration % config.save_interval == 0:
            ckpt_path = os.path.join(config.checkpoint_dir, f"iter_{iteration}.pt")
            _save_checkpoint(ckpt_path, iteration, network, optimizer, scheduler, best_network)
            _log(f"         checkpoint saved -> {ckpt_path}")

    # Final: model weights (for inference) + full checkpoint (for resume).
    torch.save(network.state_dict(), os.path.join(config.checkpoint_dir, "final.pt"))
    _save_checkpoint(
        os.path.join(config.checkpoint_dir, "final_ckpt.pt"),
        config.num_iterations, network, optimizer, scheduler, best_network,
    )
    _log("training finished")
    return network


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train an AlphaGo Zero agent for a custom board game."
    )
    parser.add_argument(
        "--game",
        required=True,
        help="dotted path to the GameState subclass, e.g. my_game.MyGame",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="module path defining get_config() returning a Config (defaults used otherwise)",
    )
    parser.add_argument("--device", default=None, help="override device (cpu / cuda / auto)")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="resume from a checkpoint: a path to iter_*.pt, or 'auto' (default) for the latest",
    )
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    config = load_config(args.config) if args.config else Config()
    if args.device:
        config.device = args.device
    game_cls = load_class(args.game)
    train(game_cls, config, resume_path=args.resume)


if __name__ == "__main__":
    main()
