import chess
import chess.engine
import random
import threading

from PySide6.QtCore import QObject, QTimer, Signal
from gui.game_mode import GameMode
from gui.players import HumanPlayer, AIPlayer


class GameController(QObject):
    board_changed = Signal()
    # НОВО: Сигнал за обновяване на етикетите с имената на играчите в UI
    players_changed = Signal()
    # Internal: carries a move computed on a worker thread back to the Qt thread.
    _ai_move_ready = Signal(object, object, int, str)

    MATERIAL_BOT_DELAY_MS = 1500

    def __init__(self, mcts_engine=None, analysis_controller=None):
        super().__init__()
        self.board = chess.Board()
        self.mcts_engine = mcts_engine
        self.analysis = analysis_controller
        self.ai_delay = 50
        self.white_player = HumanPlayer()
        self.black_player = HumanPlayer()
        self.stockfish_path = "/usr/games/stockfish"

        # Search runs off the UI thread. `_game_id` changes on every reset so a
        # result that arrives after "New Game" or a mode switch is dropped.
        self._thinking = False
        self._game_id = 0
        self._ai_move_ready.connect(self._apply_ai_move)

    @property
    def is_thinking(self) -> bool:
        return self._thinking

    def set_mode(self, mode):
        if mode == GameMode.HUMAN_VS_HUMAN:
            self.white_player, self.black_player = HumanPlayer(), HumanPlayer()
        elif mode == GameMode.HUMAN_VS_AI:
            self.white_player, self.black_player = HumanPlayer(), AIPlayer(self.mcts_engine)
        elif mode == GameMode.AI_VS_AI:
            self.white_player, self.black_player = AIPlayer(self.mcts_engine), AIPlayer(self.mcts_engine)

        # НОВО: Излъчваме сигнал, че играчите са се променили
        self.players_changed.emit()
        self.reset_game()

    def set_benchmark_mode(self, bot_type):
        """Твоят AI винаги е Бели срещу избран Бот (Черни)."""
        self.white_player = AIPlayer(self.mcts_engine)
        self.black_player = bot_type  # "random", "material", "stockfish"

        # НОВО: Излъчваме сигнал, че играчите са се променили
        self.players_changed.emit()
        self.reset_game()

    def is_ai_turn(self):
        if self.board.is_game_over(): return False
        p = self.white_player if self.board.turn == chess.WHITE else self.black_player
        return isinstance(p, (AIPlayer, str))

    def play_ai_move(self):
        """Start computing the move for the side to play. Returns immediately."""
        if self._thinking or self.board.is_game_over():
            return
        p = self.white_player if self.board.turn == chess.WHITE else self.black_player
        if not isinstance(p, (AIPlayer, str)):
            return

        self._thinking = True
        board = self.board.copy()
        game_id = self._game_id
        fen = board.fen()

        def work():
            move, info = None, None
            try:
                if isinstance(p, AIPlayer):
                    move, info = self.mcts_engine.select_move_with_info(board)
                elif p == "random":
                    move = random.choice(list(board.legal_moves))
                elif p == "material":
                    move = self._get_material_move(board)
                elif p == "stockfish":
                    move = self._get_stockfish_move(board)
            except Exception as e:  # never let the worker die silently
                print(f"AI move failed: {e}")
            self._ai_move_ready.emit(move, info, game_id, fen)

        threading.Thread(target=work, daemon=True).start()

    def _apply_ai_move(self, move, info, game_id, fen):
        """Runs on the Qt thread."""
        if game_id != self._game_id or fen != self.board.fen():
            return  # stale result from a previous game or position
        if info is not None and self.analysis:
            self.analysis.update_analysis(info)

        p = self.white_player if self.board.turn == chess.WHITE else self.black_player

        def push():
            self._thinking = False
            if game_id != self._game_id or fen != self.board.fen():
                return
            if move is not None and move in self.board.legal_moves:
                self.board.push(move)
            self.board_changed.emit()

        if p == "material":
            # The material bot answers instantly; a short pause makes it watchable.
            QTimer.singleShot(self.MATERIAL_BOT_DELAY_MS, push)
        else:
            push()

    @staticmethod
    def _get_material_move(board):
        vals = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
        moves = list(board.legal_moves)
        best_score = -9999
        best_moves = [moves[0]]
        mover = board.turn
        for m in moves:
            board.push(m)
            # Material balance from the mover's point of view (own minus opponent's).
            # The old version counted only the mover's own pieces, which captures never
            # change, so the "material" bot picked almost at random.
            own = sum(len(board.pieces(pt, mover)) * v for pt, v in vals.items())
            opp = sum(len(board.pieces(pt, not mover)) * v for pt, v in vals.items())
            board.pop()
            score = own - opp
            if score > best_score:
                best_score, best_moves = score, [m]
            elif score == best_score:
                best_moves.append(m)
        return random.choice(best_moves)

    def _get_stockfish_move(self, board):
        try:
            with chess.engine.SimpleEngine.popen_uci(self.stockfish_path) as eng:
                res = eng.play(board, chess.engine.Limit(time=0.05))
                return res.move
        except Exception:
            return random.choice(list(board.legal_moves))

    def on_human_move(self, move):
        if self.board.is_game_over() or self.is_ai_turn(): return
        self.board.push(move)
        if self.analysis: self.analysis.clear_analysis()
        self.board_changed.emit()

    def reset_game(self):
        self._game_id += 1
        self._thinking = False
        self.board.reset()
        if self.analysis: self.analysis.clear_analysis()
        self.board_changed.emit()