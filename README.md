This repository contains an **AlphaZero-inspired chess engine**, developed as part of my MSc thesis.
The project focuses on building a complete and understandable reinforcement learning system, combining a neural network (encoder + policy + value) with Monte Carlo Tree Search (MCTS), trained primarily through self-play under limited computational resources.

**Key Features**

- Neural network with shared encoder + policy and value heads
- Monte Carlo Tree Search guided by neural priors
- Self-play reinforcement learning pipeline
- Supervised warm-start to stabilize early training
- Custom PySide6 GUI for human–AI and AI–AI games
- Clean separation between model, search, training, and UI layers

**Architecture Overview**

Encoder – transforms chess positions into a learned representation
Policy head – predicts a probability distribution over legal moves
Value head – estimates the expected game outcome
MCTS – refines network predictions through guided search

The system **does not** rely on handcrafted chess heuristics and learns entirely from data.

**Training Insights**

Training revealed that AlphaZero-style systems are highly sensitive to instability:
- Naïve scaling of simulations can lead to policy collapse
- Training quality depends more on data generation than raw compute
- Stable learning requires active monitoring and intervention

This effectively turns the process into **Human-in-the-Loop Reinforcement Learning**.

**Results**

Approximate playing strength: ~800 ELO
Stable, non-random gameplay
Fully functional end-to-end system (training → evaluation → play)


**Takeaway**

AlphaZero-like systems do not train on autopilot.
Successful learning is an engineering problem, not just an algorithmic one.

## Setup

Python 3.10+.

```bash
pip install -e ".[gui,train,dev]"
```

For CPU-only machines, install PyTorch first with
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Paths are resolved relative to the repository (see `config/paths.py`). Override them with
environment variables when needed:

| Variable | Default | Used for |
| --- | --- | --- |
| `CHESS_AI_MODEL` | RL checkpoint, else `training/alpha_zero_supervised.pth` | weights the GUI loads |
| `CHESS_AI_SIMS` | `2000` | MCTS simulations per GUI move |
| `CHESS_AI_DATA` | `datasets/` | processed training shards |
| `CHESS_AI_ROOT` | repository folder | project root |

## Running

```bash
python -m gui.app                                  # desktop GUI
python -m data.generate_labeled_data               # build supervised shards from data/datachess_games.db
python -m training.train                           # supervised training
python -m training.RL_pipeline --episodes 50       # self-play RL (add --value_shaping for the old targets)
```

The GUI looks for `training/rl/checkpoints/alpha_zero_rl_checkpoint_final.pth`, then
`models/alpha_zero_rl_checkpoint_final.pth`, then the supervised model. If none exists it
stops with an error instead of playing random moves.

## Engine v2 (`az/`)

The v2 engine replaces the original training stack (kept in `training/` for the thesis
results; its checkpoints still load in the GUI).

| | v1 (`training/`) | v2 (`az/`) |
| --- | --- | --- |
| Input | 15 planes, no castling / en passant / repetition | 21 planes incl. castling, en passant, repetition, 50-move clock |
| Black's view | rotated 180° | mirrored vertically (king stays on the e-file) |
| Policy | 64x64 + promotions (collisions) | standard 8x8x73 |
| Network | 3 conv layers, 0.7M params | residual tower with squeeze-excitation, size set per run |
| Search | one position per network call | batched across leaves and across games, tree reuse |
| RL | 2 games / episode, no gating | parallel self-play, playout-cap randomization, gating |

### Training a v2 network

```bash
# 1. Data: a Lichess monthly dump from https://database.lichess.org/
python -m az.data lichess lichess_db_standard_rated_2024-01.pgn.zst --out datasets/v2 --max-games 300000

# 2. Supervised pre-training
python -m az.train --data datasets/v2 --out training/v2/supervised.pt --blocks 6 --channels 64 --steps 100000

# 3. Self-play RL (resumes automatically; mixes in 25% supervised data)
python -m az.rl --init training/v2/supervised.pt --work training/v2/rl --supervised datasets/v2/train

# 4. Measure strength
python -m az.arena stockfish training/v2/rl/best.pt --stockfish /path/to/stockfish --elo 1350 1600 1800
```

The GUI picks up `training/v2/rl/best.pt` (or `training/v2/supervised.pt`) automatically.

## Tests

```bash
pytest -q
ruff check .
```

CI runs both on every push and pull request.
