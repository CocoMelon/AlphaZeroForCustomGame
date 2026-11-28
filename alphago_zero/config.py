"""Configuration for the AlphaGo Zero training pipeline.

Every tunable knob of the agent lives here so experiments can be changed
without touching the core code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # ------------------------------------------------------------------ MCTS
    c_puct: float = 5.0             # exploration constant in the PUCT formula
    num_simulations: int = 400      # MCTS simulations per move during self-play
    num_simulations_eval: int = 200  # MCTS simulations per move during evaluation
    dirichlet_alpha: float = 0.03   # Dirichlet noise concentration (smaller => flatter)
    dirichlet_epsilon: float = 0.25  # weight of Dirichlet noise blended into root priors
    temperature_threshold: int = 30  # number of opening moves played with temperature = 1

    # --------------------------------------------------------------- Network
    # Lightweight preset (~2.6M params at 41x41). The original AlphaGo Zero
    # scale is: num_res_blocks=19 (or 40), num_filters=256, value_hidden_size=256.
    num_res_blocks: int = 8         # residual blocks in the trunk
    num_filters: int = 128          # filters in the residual trunk
    value_hidden_size: int = 128    # hidden size of the value head
    # "conv" = lightweight 1x1-conv policy head (for board-cell action spaces);
    # "fc"  = original AlphaGo Zero head, works for ANY action size (incl. 4-direction games).
    policy_head_type: str = "fc"

    # ------------------------------------------------------------- Self-play
    num_self_play_games: int = 100  # games played per training iteration

    # -------------------------------------------------------------- Training
    num_iterations: int = 100
    train_steps_per_iteration: int = 1000
    batch_size: int = 2048
    replay_buffer_size: int = 500_000
    min_buffer_size: int = 0        # start training once the buffer holds this many samples
    lr: float = 0.02
    momentum: float = 0.9
    weight_decay: float = 1e-4      # L2 regularization coefficient
    lr_milestones: List[int] = field(default_factory=list)  # step counts at which lr decays
    lr_gamma: float = 0.1

    # ---------------------------------------------- Evaluation / checkpoint
    eval_interval: int = 1          # evaluate the new network every N iterations
    eval_games: int = 20            # games played when evaluating
    eval_win_rate_threshold: float = 0.55  # replace the best network above this win rate
    checkpoint_dir: str = "checkpoints"
    save_interval: int = 10         # save a periodic checkpoint every N iterations (0 = off)
    best_model_path: str = "checkpoints/best.pt"

    # --------------------------------------------------------------- Logging
    game_log_interval: int = 1      # self-play progress every N games (0 = off)
    move_log_interval: int = 100    # self-play progress every N moves (0 = off)
    train_log_interval: int = 100   # training progress every N steps (0 = off)

    # -------------------------------------------------------------- Hardware
    device: str = "auto"            # "auto", "cpu", or "cuda"
