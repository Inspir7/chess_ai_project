"""AlphaZero-style chess engine, version 2.

Modules:
  encoding  board -> input planes, move <-> policy index (v2, plus a v1 adapter for old checkpoints)
  model     residual network and checkpoint save/load (checkpoints carry their own config)
  evaluator batched network evaluation restricted to legal moves
  mcts      batched MCTS with virtual loss and tree reuse
  engine    high-level "best move for this position" API used by the GUI
  selfplay  many games in parallel, one batched network call per step
  data      Lichess PGN -> compact training shards
  train     supervised training
  rl        self-play reinforcement learning loop with gating
  arena     matches between networks and against Stockfish
"""
