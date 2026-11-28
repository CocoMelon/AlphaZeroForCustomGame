# AlphaGo Zero 下棋智能体（自定义棋局，41×41）

使用与 **AlphaGo Zero** 相同的模型架构，为一个自定义棋局游戏实现完整的下棋智能体，包括：

| 组件 | 文件 | 说明 |
| --- | --- | --- |
| 特征提取（ResNet） | `network.py` | 残差主干 + 策略头 + 价值头 |
| 策略网络 | `network.py` | 输出所有动作上的概率分布（softmax） |
| 价值网络 | `network.py` | 用 `tanh` 输出 `(-1, 1)`，表示当前局面下当前行棋方的胜率 |
| 蒙特卡洛树搜索 | `mcts.py` | PUCT 选择、Dirichlet 噪声、自对弈走子 |
| 抽象游戏接口 | `game.py` | 定义训练智能体所需的全部接口，**具体游戏规则不实现** |
| 自对弈 | `self_play.py` | 生成 `(局面, 策略 π, 胜负 z)` 训练样本 |
| 经验回放 | `replay_buffer.py` | 滑动窗口经验池 |
| 训练循环 | `train.py` | 自对弈 → 训练 → 评估 → 反复 |

棋盘大小固定为 **41×41**。

---

## 1. 网络架构（与 AlphaGo Zero 一致）

```
输入 planes (num_channels, 41, 41)
        │
   Conv3x3 → BN → ReLU          # 输入投影到 num_filters 通道
        │
   ┌─────────────┐  × num_res_blocks    # 残差块
   │ Conv3x3 → BN → ReLU → Conv3x3 → BN │
   └──── +skip ──┘  (输出 + 输入，再 ReLU)
        │
   ┌────┴─────────────────────┐
   │ 策略头 policy head        │  价值头 value head
   │ Conv1x1 → BN → ReLU      │  Conv1x1 → BN → ReLU
   │ FC(2·41² → action_size)  │  FC(41² → 256) → ReLU
   │ softmax → 概率分布 π      │  FC(256 → 1) → tanh → (-1,1)
   └──────────────────────────┘
```

* 策略头有两种实现（由 `config.policy_head_type` 选择）：
  * `"fc"`（原版 AlphaGo Zero）：`Conv1x1→2通道→BN→ReLU→FC(2·41²→action_size)`，在 41×41 上有约 566 万参数；
  * `"conv"`（轻量版，默认）：`Conv1x1` 直接输出每个格子一个 logit，额外动作（如停一手）由全局池化后的小 MLP 输出，几乎不占参数。
* 训练损失：`L = (z − v)² − πᵀ log p + c·‖θ‖²`（价值 MSE + 策略交叉熵 + L2 正则）。
* 价值输出 `v` 表示**当前行棋方**的预期结果：`+1` 必胜、`−1` 必败、`0` 平局。
* MCTS 中走子依据的是**访问次数分布** `N(s,a)`，而不是网络直接输出的概率。

---

## 2. 目录结构

```
alphago_zero/
├── __init__.py         # 统一导出
├── config.py           # 全部超参数（dataclass）
├── game.py             # 抽象游戏接口 GameState
├── trail_territory.py  # 具体游戏：轨迹领地（41×41，红蓝双方）
├── network.py          # ResNet + 策略头 + 价值头
├── mcts.py             # 蒙特卡洛树搜索
├── replay_buffer.py    # 经验回放池
├── self_play.py        # 自对弈与网络评估
├── train.py            # 训练循环 + 命令行入口
├── utils.py            # 对称变换 / 设备 / 反射加载等工具
└── requirements.txt
```

---

## 3. 如何实现你自己的游戏

你只需继承 `alphago_zero.game.GameState`，实现以下接口（其余全部由框架驱动）：

```python
from alphago_zero.game import GameState
import numpy as np

class MyGame(GameState):
    @property
    def board_size(self) -> int: ...          # 41
    @property
    def action_size(self) -> int: ...         # 动作总数，通常 >= 41*41
    @property
    def num_channels(self) -> int: ...        # 观测特征平面数

    @staticmethod
    def initial_state() -> "MyGame": ...      # 初始局面
    def clone(self) -> "MyGame": ...          # 深拷贝

    def current_player(self) -> int: ...      # 返回 +1 或 -1
    def get_observation(self) -> np.ndarray:  # (num_channels, 41, 41) float32，以当前行棋方视角
    def get_valid_moves(self) -> np.ndarray:  # (action_size,) 布尔掩码，True=合法
    def step(self, action: int) -> "MyGame":  # 落子后返回新局面（不修改自身）

    def is_terminal(self) -> bool: ...        # 游戏是否结束
    def get_result(self, player: int) -> float:  # +1 胜 / -1 负 / 0 平（player 视角）
```

关键约定（务必遵守）：

1. **玩家编码**：只有 `+1` 和 `-1` 两方，每步交替。
2. **观测视角**：`get_observation()` 必须返回“以当前行棋方视角”的平面（例如“我的棋子 / 对方棋子”分开放），这样价值网络输出才能始终解释为“当前方胜率”。
3. **动作编码**：一个整数 `0..action_size-1`。默认的对称增强假设前 `41*41` 个动作按行优先映射到棋盘格子、多余动作（如“停一手”）排在末尾且对称不变；如不符请覆写 `get_symmetries`。

### 运行训练

```bash
# 1) 安装依赖
pip install -r alphago_zero/requirements.txt

# 2) 用你的游戏类启动训练（dotted path 方式）
python -m alphago_zero.train --game my_game.MyGame

# 或直接在脚本中调用
from alphago_zero.train import train
from alphago_zero.config import Config
from my_game import MyGame

config = Config()
config.num_simulations = 100        # 41x41 棋盘很大，建议先调小
config.num_res_blocks = 10
config.num_self_play_games = 20
config.batch_size = 512
train(MyGame, config)
```

---

## 4. 关键超参数说明（`config.py`）

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `c_puct` | 5.0 | PUCT 探索系数 |
| `num_simulations` | 400 | 自对弈每步的 MCTS 模拟次数 |
| `dirichlet_alpha` / `dirichlet_epsilon` | 0.03 / 0.25 | 根节点 Dirichlet 噪声，防止策略过早收敛 |
| `temperature_threshold` | 30 | 开局前 30 步按访问次数采样，之后取最优 |
| `num_res_blocks` / `num_filters` | 8 / 128 | 残差块数量与通道数（轻量档；原版 AlphaGo Zero 为 19/256） |
| `value_hidden_size` | 128 | 价值头隐藏层大小 |
| `policy_head_type` | conv | 策略头类型：`conv` 轻量（推荐 41×41）/ `fc` 原版 |
| `lr` / `momentum` / `weight_decay` | 0.02 / 0.9 / 1e-4 | SGD 优化器与 L2 正则 |
| `batch_size` / `replay_buffer_size` | 2048 / 500000 | 训练批大小 / 经验池容量 |

**当前默认参数是轻量档**，在 41×41、`num_channels=17`、`action_size=1682` 下总参数量约 **260 万**。若想更轻或更强：

| 规模 | 配置（其余保持默认） | 41×41 参数量 |
| --- | --- | --- |
| 超轻 | `num_filters=64` `num_res_blocks=4` `value_hidden_size=64` | ~56 万 |
| 轻量（默认） | `num_filters=128` `num_res_blocks=8` `value_hidden_size=128` | ~260 万 |
| 中等 | `num_filters=192` `num_res_blocks=12` `value_hidden_size=192` | ~570 万 |
| 原版 AlphaGo Zero | `num_filters=256` `num_res_blocks=19` `policy_head_type="fc"` | ~2856 万 |

> 若切换回 `policy_head_type="fc"`，41×41 的策略头全连接层会固定增加约 566 万参数，因此轻量化时务必保持 `"conv"`。

---

## 5. 计算量提醒（重要）

41×41 棋盘的合法落点多达 1681 个，是 19×19 围棋的 4.7 倍。AlphaGo Zero 在 19×19 上训练动用了数千 TPU 长达 40 天，因此**直接用默认参数在单机上跑完整训练是不现实的**。建议：

* 先把 `num_simulations`、`num_res_blocks`、`num_self_play_games`、`num_iterations` 大幅调小做验证；
* 验证通过后再按算力逐步放大。

可选的性能优化（当前为清晰可读的参考实现，未包含）：

* MCTS 叶子节点**批量评估**（一次前向评估多个叶子）；
* **虚拟损失**并行搜索；
* 复用上一棵树，避免每步从头重建；
* 训练时对 `(obs, π)` 施加 8 种对称变换做数据增强（接口已预留 `get_symmetries`，在 `train_step` 前调用即可）。

---

## 6. 已实现的游戏：轨迹领地（`trail_territory.py`）

`TrailTerritory` 继承自抽象类 `GameState`，实现了以下规则（含少量必要解释，均已写入代码 docstring）：

* 红(+1)、蓝(-1) 对称出生（默认红 (10,20) 朝下、蓝 (30,20) 朝上），41×41，含 180° 对称的默认障碍物，交替行动。
* 每回合向「非背后」的三个方向之一移动一格，朝向变为移动方向，原格子留下**轨迹**。
* 轨迹 + 蛇头把一片区域围死时，该区域（含外围轨迹一圈，障碍物除外）变为**领地**，围成领地的轨迹消失。
* 撞障碍物 / 轨迹 → **死亡重生**：回出生点、清空自己的全部轨迹，下回合直接恢复。
* 踩到对方蛇头 → **对方死亡重生**（本方正常完成移动）。
* 600 回合（双方合计 600 次行动）结束，领地多者胜。

关键实现说明：

* **动作空间**：4 个绝对方向（0=上 1=下 2=左 3=右），`action_size=4`；每回合把「背后」和出界方向 mask 掉。
* **围城判定**：用洪水填充——墙 = 障碍物 + 全部轨迹 + 双方蛇头；从边界不可达的非墙格子即为「被围」。仅当某区域边界**完全**由本方轨迹/蛇头构成时才占领（障碍物口袋、对方墙不占）。蛇头作为围栏的最后一格，因此围城无需踩到自己的轨迹（那会触发死亡）。
* **观测**：15 个通道（我方/对方领地、轨迹、蛇头、障碍物、双方朝向 one-hot），始终以当前行棋方视角。
* **策略头**：因动作空间是「方向」而非「棋盘格子」，请使用 `policy_head_type="fc"`（该头在 `action_size=4` 下反而只有约 1.3 万参数）。已提供 `get_config()` 工厂自动配好。

### 训练轨迹领地游戏

```python
from alphago_zero.train import train
from alphago_zero.trail_territory import TrailTerritory, get_config

cfg = get_config()          # 已把 policy_head_type 设为 "fc"
cfg.num_simulations = 100   # 4 动作空间，模拟次数可适当降低
train(TrailTerritory, cfg)
```

或命令行（`--config` 指向提供 `get_config()` 的模块）：

```bash
python -m alphago_zero.train --game alphago_zero.trail_territory.TrailTerritory \
       --config alphago_zero.trail_territory
```

## 7. 与 AlphaGo Zero 论文的对应关系

* 残差主干 / 双头网络 → `network.py`（Silver et al. 2017, Fig. 1）。
* PUCT 选择 `Q + c_puct·P·√N / (1+n)`、根节点 Dirichlet 噪声、访问次数走子 → `mcts.py`。
* 温度调度（前 30 步 τ=1，之后贪心）→ `self_play.py`。
* 目标价值 `z` 取真实终局结果、策略目标 π 取 MCTS 访问次数分布 → `self_play.py`。
* 新网络胜率 ≥55% 才替换最佳网络 → `train.py`。
