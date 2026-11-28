"""Quick-start training script for the trail-territory (轨迹领地) game.

Usage
-----
    python train_tt.py                 # 使用默认的 GPU 档参数开始训练
    python train_tt.py --quick         # 极小参数，几十秒内验证整个流程能跑通
    python train_tt.py --device cpu    # 没有 GPU 时强制用 CPU（会很慢）
    python train_tt.py --num-simulations 200 --games 50 --iterations 500
    python train_tt.py --max-rounds 100  # 用更短的对局做快速迭代（正式对局为 600）

说明
----
这是 AlphaGo Zero 式训练。默认参数按 GPU（如 RTX 4080）调校；没有 GPU 时请先
跑一次 ``--quick`` 验证流程，再大幅调小参数在 CPU 上跑。
"""
from __future__ import annotations

import argparse

from alphago_zero.config import Config
from alphago_zero.trail_territory import TrailTerritory
from alphago_zero.train import train


def make_config(quick: bool, device: str) -> Config:
    cfg = Config()
    cfg.policy_head_type = "fc"   # 动作空间是 4 个方向，必须用 fc 策略头
    cfg.dirichlet_alpha = 0.3     # 4 动作空间：噪声浓度应比 Go(0.03) 大

    if quick:
        cfg.num_res_blocks = 2
        cfg.num_filters = 32
        cfg.value_hidden_size = 32
        cfg.num_simulations = 4
        cfg.num_simulations_eval = 2
        cfg.num_self_play_games = 2
        cfg.train_steps_per_iteration = 4
        cfg.batch_size = 32
        cfg.num_iterations = 2
        cfg.eval_games = 2
        cfg.checkpoint_dir = "checkpoints_quick"
    else:
        # GPU 档（按 RTX 4080 级别调校）
        cfg.num_res_blocks = 10
        cfg.num_filters = 128
        cfg.value_hidden_size = 128
        cfg.num_simulations = 100         # 每步 MCTS 模拟次数
        cfg.num_simulations_eval = 50
        cfg.num_self_play_games = 30      # 每轮自对弈局数
        cfg.train_steps_per_iteration = 1000
        cfg.batch_size = 256              # 41x41 + 128通道激活显存大，1024 会 OOM
        cfg.replay_buffer_size = 500_000
        cfg.num_iterations = 200
        cfg.eval_games = 40
        cfg.checkpoint_dir = "checkpoints"

    cfg.device = device
    return cfg


def main() -> None:
    p = argparse.ArgumentParser(description="训练轨迹领地游戏智能体")
    p.add_argument("--quick", action="store_true", help="极小参数，快速验证流程")
    p.add_argument("--device", default="auto", help="auto / cpu / cuda")
    p.add_argument("--num-simulations", type=int, default=None)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--games", type=int, default=None)
    p.add_argument("--max-rounds", type=int, default=None, help="对局长度（默认 600）")
    p.add_argument("--resume", nargs="?", const="auto", default=None,
                   help="断点续训：checkpoint 路径，或不带值(auto)自动找最新 iter_*.pt")
    args = p.parse_args()

    cfg = make_config(args.quick, args.device)
    if args.num_simulations is not None:
        cfg.num_simulations = args.num_simulations
        cfg.num_simulations_eval = max(1, args.num_simulations // 2)
    if args.iterations is not None:
        cfg.num_iterations = args.iterations
    if args.games is not None:
        cfg.num_self_play_games = args.games

    # 默认 600 回合；如需更短对局做快速迭代，用 ShortGame 包装
    max_rounds = args.max_rounds if args.max_rounds is not None else 600
    if max_rounds != 600:
        class ShortGame(TrailTerritory):
            @staticmethod
            def initial_state():
                return TrailTerritory(max_rounds=max_rounds)
        game_cls = ShortGame
    else:
        game_cls = TrailTerritory

    train(game_cls, cfg, resume_path=args.resume)


if __name__ == "__main__":
    main()
