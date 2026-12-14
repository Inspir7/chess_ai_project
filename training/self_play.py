import chess
import torch
import numpy as np
import random

from training.mcts import MCTS
from training.move_encoding import move_to_index, get_total_move_count
from training.board_encoding import board_to_input, canonical_move


# ============================================================
# ILLEGAL-MOVE MASKING (запазваме го за съвместимост)
# ============================================================
def mask_illegal(policy_logits, board):
    """
    Получава 1D тензор policy_logits и занулява нелегални ходове.
    """
    total = get_total_move_count()
    mask = torch.full((total,), float('-inf'), device=policy_logits.device)
    for mv in board.legal_moves:
        idx = move_to_index(mv)
        if idx is not None and 0 <= idx < total:
            mask[idx] = 0.0

    masked = policy_logits + mask
    if torch.isinf(masked).all():
        masked = torch.zeros_like(masked)

    return torch.softmax(masked, dim=0)


# ============================================================
# HELPER: Material Evaluation
# ============================================================
def static_material_eval(board: chess.Board) -> float:
    """
    Връща оценка [-1, 1] от гледна точка на БЕЛИТЕ.
    Използва се за 'Adjudication' (служебна победа).
    """
    piece_values = {
        chess.PAWN: 1.0,
        chess.KNIGHT: 3.0,
        chess.BISHOP: 3.1,
        chess.ROOK: 5.0,
        chess.QUEEN: 9.0,
    }

    # Броим материал
    w_mat = sum(len(board.pieces(pt, chess.WHITE)) * val for pt, val in piece_values.items())
    b_mat = sum(len(board.pieces(pt, chess.BLACK)) * val for pt, val in piece_values.items())

    diff = w_mat - b_mat

    # Нормализация:
    # 4 точки предимство (напр. лека фигура + пешка) дава ~0.76
    # 5 точки (Топ) дава ~0.85
    return float(np.tanh(diff / 4.0))


# ============================================================
# Temperature sampling
# ============================================================
def sample_move_from_pi(pi_dict, temperature=1.0):
    moves = list(pi_dict.keys())

    # --- FIX: Защита срещу празен MCTS ---
    if not moves:
        return None

    probs = np.array(list(pi_dict.values()), dtype=np.float32)

    if probs.sum() <= 0:
        probs = np.ones(len(moves), dtype=np.float32) / len(moves)
    else:
        probs = probs / probs.sum()

    if temperature <= 1e-6:
        return moves[int(np.argmax(probs))]

    scaled = probs ** (1.0 / temperature)
    scaled /= scaled.sum()
    return random.choices(moves, weights=scaled, k=1)[0]


# ============================================================
# ADJUDICATION HELPER (Помощна функция за приключване)
# ============================================================
def _finish_with_adjudication(examples, winner_z, result_str, ply):
    """
    Приключва играта служебно и записва резултата за всички събрани стъпки.
    winner_z: 1.0 (Бели печелят) или -1.0 (Черни печелят)
    """
    final_examples = []
    for (state_np, pi_np, player) in examples:
        # player е 1 (Бели) или -1 (Черни)
        # Ако winner_z=1 (Бели) и player=1 (Бели) -> value = 1
        # Ако winner_z=1 (Бели) и player=-1 (Черни) -> value = -1
        v = float(np.clip(winner_z * player, -1.0, 1.0))
        final_examples.append((state_np, pi_np, v))

    return final_examples, result_str, ply


# ============================================================
# FULL SELF-PLAY EPISODE
# ============================================================
def play_episode(
        model,
        device,
        frozen_model=None,
        simulations=200,
        base_temperature=1.0,
        verbose=False,
        max_steps=220,  # Увеличено, за да има време за игра
        value_shaping=False,
):
    """
    Play one self-play game and return (examples, result_str, ply).

    examples: list of (state CHW, pi vector, value) where state and pi are both in
    the side-to-move frame. Only the learner's moves are recorded when a frozen
    opponent is used.

    value_shaping: if False (default), value targets are the true game result
    (draws and unfinished games score 0). If True, uses the older material-based
    shaping (drawn games with a material edge score -0.8 for the side ahead,
    unfinished games score tanh(material / 4)).
    """
    board = chess.Board()

    # 1. Настройка на моделите (Main vs Frozen)
    use_frozen = (frozen_model is not None)
    # Случайно избираме кой цвят да е "слабият" (Frozen) модел
    frozen_player_color = random.choice([chess.WHITE, chess.BLACK]) if use_frozen else None

    # Основен модел (Тигъра) - пълни симулации
    mcts_main = MCTS(model, device, simulations=simulations, add_noise=True)

    # Frozen модел (Опонента) - намалени симулации (по-слаб)
    if use_frozen:
        frozen_sims = max(10, int(simulations * 0.5))  # 50% от силата
        mcts_frozen = MCTS(frozen_model, device, simulations=frozen_sims, add_noise=True)
    else:
        mcts_frozen = None

    total_moves = get_total_move_count()
    examples = []
    ply = 0

    # Праг за служебна победа (Adjudication threshold)
    # 0.75 отговаря на ~4 пешки предимство.
    #MERCY_THRESHOLD = 0.75
    # НОВО: 0.98 (практически трябва да си взел всичко, за да спре играта без мат)
    # СТАРО:
    # MERCY_THRESHOLD = 0.98
    # (Това изисква да си взел ВСИЧКО, за да ти даде служебна победа)

    # НОВО:
    #MERCY_THRESHOLD = 0.85
    # (Това е равно на предимство от Топ или повече.
    # Ако AI поведе с Топ, спираме играта и му казваме "ТИ ПОБЕДИ".
    # Така то ще се научи, че материалното предимство води директно до победа.)

    # СТАРО: MERCY_THRESHOLD = 0.85

    # НОВО: Фаза 2 - Killer Instinct
    # Слагаме го на 0.99. Това означава, че играта спира само ако имаме Дама + Топове повече.
    # За всичко по-малко (примерно само един Топ повече) - ТРЯБВА ДА МАТИРА!
    MERCY_THRESHOLD = 0.99

    # ================= GAME LOOP =================
    while not board.is_game_over(claim_draw=True) and ply < max_steps:

        # --- A) Проверка за Adjudication (Служебна победа) ---
        # Правим го само след 20-тия ход, за да не прекъсваме гамбити в дебюта
        if ply > 20:
            mat_score = static_material_eval(board)  # Връща (white_advantage)

            # Ако Белите водят с много
            if mat_score > MERCY_THRESHOLD:
                return _finish_with_adjudication(examples, 1.0, "1-0 (Adj)", ply)

            # Ако Черните водят с много (mat_score е отрицателен)
            elif mat_score < -MERCY_THRESHOLD:
                return _finish_with_adjudication(examples, -1.0, "0-1 (Adj)", ply)

        # --- B) Температура (Exploration) ---
        if ply < 30:
            T = base_temperature
        else:
            # БЕШЕ: T = base_temperature * 0.5

            # НОВО: Твърд таван от 0.2 след 30-тия ход.
            # Това казва: "Стига глупости, намери най-добрия ход и го матирай!"
            T = min(base_temperature * 0.5, 0.2)

        # --- C) Избор кой MCTS да мисли ---
        is_frozen_turn = use_frozen and (board.turn == frozen_player_color)

        if is_frozen_turn:
            pi_dict = mcts_frozen.run(board, move_number=ply)
        else:
            pi_dict = mcts_main.run(board, move_number=ply)

        # --- D) Record the learner's position (never the frozen opponent's) ---
        # The policy target must be in the same side-to-move frame as the input,
        # so Black's moves are rotated exactly like the board.
        if not is_frozen_turn:
            pi_vector = np.zeros(total_moves, dtype=np.float32)
            for mv, p in pi_dict.items():
                idx = move_to_index(canonical_move(mv, board.turn))
                if 0 <= idx < total_moves:
                    pi_vector[idx] += p

            arr = np.ascontiguousarray(board_to_input(board), dtype=np.float32)
            player = 1 if board.turn == chess.WHITE else -1
            examples.append((arr, pi_vector, player))

        # --- E) Изиграване на ход ---
        move = sample_move_from_pi(pi_dict, temperature=T)

        # =========================================================
        # ЗАЩИТНА СТЕНА (THE FIREWALL)
        # =========================================================

        # 1. Проверка дали ходът е легален на ТАЗИ дъска
        if move is not None:
            if move not in board.legal_moves:
                # Тук хващаме "призрачните" ходове (g2g4 като черни)
                # print(f"[WARN] Illegal move intercepted: {move}") # Може да разкоментираш за дебъг
                move = None  # Изхвърляме го и отиваме на fallback

        # 2. Fallback: Ако няма ход или е бил нелегален -> Случаен
        if move is None:
            if board.legal_moves.count() > 0:
                move = random.choice(list(board.legal_moves))
            else:
                break  # Мат или Пат

        # 4. Изпълнение
        board.push(move)
        ply += 1

    # ================= END OF GAME =================
    # Note: this used to be a `while ... else:` block. Python runs a loop's `else`
    # whenever the loop ends without `break`, so finished games were overwritten
    # with the timeout branch and checkmates never produced a +1/-1 target.
    if board.is_game_over(claim_draw=True):
        r = board.result(claim_draw=True)
        if r == "1-0":
            final_z = 1.0
        elif r == "0-1":
            final_z = -1.0
        else:
            # Draw (stalemate, repetition, 50-move rule, insufficient material)
            mat_score = static_material_eval(board)
            if value_shaping and abs(mat_score) > 0.4:
                # Penalise the side that was ahead in material but only drew
                final_z = -0.8 * np.sign(mat_score)
            else:
                final_z = 0.0
    else:
        # Move limit reached without a result
        final_z = static_material_eval(board) if value_shaping else 0.0
        r = "*"

    # Присвояване на резултата към всички стъпки
    final_examples = []
    for (state_np, pi_np, player) in examples:
        v = float(np.clip(final_z * player, -1.0, 1.0))
        final_examples.append((state_np, pi_np, v))

    if verbose:
        print(f"[Self-Play] result={r}, len={ply}, final_z={final_z:.3f}")

    return final_examples, r, ply