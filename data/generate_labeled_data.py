import sqlite3
import numpy as np
import chess
import random
import multiprocessing

from config.paths import GAMES_DB_PATH, PROCESSED_DIR
from pathlib import Path


from training.move_encoding import move_to_index, get_total_move_count

TOTAL_MOVES = get_total_move_count()


# ============================================================
# 1. HELPER FUNCTIONS
# Board encoding lives in training/board_encoding.py; re-exported here so
# older imports (`from data.generate_labeled_data import fen_to_tensor`) still work.
# ============================================================
from training.board_encoding import (  # noqa: E402,F401
    determine_phase,
    fen_to_tensor,
    get_canonical_data,
)


def get_value_target(result_str, original_turn):
    if result_str == "1-0":
        winner = chess.WHITE
    elif result_str == "0-1":
        winner = chess.BLACK
    else:
        return 0.0

    if winner == original_turn:
        return 1.0
    else:
        return -1.0


# ============================================================
# 2. GAME PROCESSOR (WORKER)
# ============================================================

def process_game(row):
    """Обработва ЕДНА игра."""
    moves_uci_str, result_str = row
    if not moves_uci_str: return []

    board = chess.Board()
    samples = []

    try:
        moves = moves_uci_str.split()
        for move_str in moves:
            next_move = chess.Move.from_uci(move_str)

            original_turn = board.turn

            # ВАЖНО: Тук променяме логиката, за да не завъртаме два пъти!

            # А) За POLICY (Target) ни трябва завъртяният ход:
            _, canon_move = get_canonical_data(board, next_move)

            # Б) За TENSOR (Input) подаваме СУРОВАТА дъска на fen_to_tensor
            # (Тя вече сама ще си я завърти вътре)
            state_tensor = fen_to_tensor(board)

            # Create Policy Vector
            policy_vector = np.zeros(TOTAL_MOVES, dtype=np.float32)
            idx = move_to_index(canon_move)
            if 0 <= idx < TOTAL_MOVES:
                policy_vector[idx] = 1.0

            # Value Target
            value_target = get_value_target(result_str, original_turn)

            samples.append((state_tensor, policy_vector, value_target))
            board.push(next_move)

    except ValueError:
        pass

    return samples


# ============================================================
# 3. PARALLEL MANAGER
# ============================================================

def save_batch(samples, folder_path, prefix, batch_idx):
    if not samples: return
    states, policies, values = zip(*samples)

    folder_path = Path(folder_path)
    path_states = folder_path / f"{prefix}_states_{batch_idx}.npy"
    path_policies = folder_path / f"{prefix}_policies_{batch_idx}.npy"
    path_values = folder_path / f"{prefix}_values_{batch_idx}.npy"

    np.save(path_states, np.array(states, dtype=np.float32))
    np.save(path_policies, np.array(policies, dtype=np.float32))
    np.save(path_values, np.array(values, dtype=np.float32))

    print(f"  -> Saved batch {batch_idx} in '{folder_path}' ({len(samples)} pos)")


def parallel_process_games(rows, output_folder, file_prefix, num_workers=6, games_per_chunk=1000):
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    print(f"Created directory: {output_folder}")

    print(f"Starting processing for '{file_prefix}' -> {output_folder} ...")

    pool = multiprocessing.Pool(num_workers)
    total_samples_buffer = []
    batch_counter = 0

    for i in range(0, len(rows), games_per_chunk):
        chunk = rows[i: i + games_per_chunk]
        results = pool.map(process_game, chunk)

        for game_samples in results:
            total_samples_buffer.extend(game_samples)

        if len(total_samples_buffer) >= 50000:
            save_batch(total_samples_buffer, output_folder, file_prefix, batch_counter)
            total_samples_buffer = []
            batch_counter += 1

    if total_samples_buffer:
        save_batch(total_samples_buffer, output_folder, file_prefix, batch_counter)

    pool.close()
    pool.join()


# ============================================================
# 4. MAIN
# ============================================================

if __name__ == "__main__":
    multiprocessing.freeze_support()

    DB_PATH = GAMES_DB_PATH
    TRAIN_DIR = PROCESSED_DIR / "train"
    VAL_DIR = PROCESSED_DIR / "val"
    TEST_DIR = PROCESSED_DIR / "test"

    for d in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"Reading games from {DB_PATH}...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT moves_uci, result FROM games WHERE moves_uci IS NOT NULL LIMIT 20000")

    rows = cursor.fetchall()
    conn.close()

    print(f"Loaded {len(rows)} games total.")
    random.shuffle(rows)

    n = len(rows)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    train_games = rows[:train_end]
    val_games = rows[train_end:val_end]
    test_games = rows[val_end:]

    print(f"Splitting data: Train={len(train_games)}, Val={len(val_games)}, Test={len(test_games)}")

    parallel_process_games(train_games, TRAIN_DIR, "train")
    parallel_process_games(val_games, VAL_DIR, "val")
    parallel_process_games(test_games, TEST_DIR, "test")

    print("\n✅ READY! All data generated correctly.")