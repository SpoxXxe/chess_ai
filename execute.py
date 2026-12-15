import sys
import numpy as np
import torch
import chess

import model as model_module

MODEL_PATH = "chest_cnn.pt"

ENGINE_NAME = "TorchChessEngine"
ENGINE_AUTHOR = "spoxetop"


def board_to_tensor_full(board: chess.Board) -> torch.Tensor:
    """Encode a python-chess Board into an (18, 8, 8) tensor.

    Planes 0-5:  white pawn, knight, bishop, rook, queen, king
    Planes 6-11: black pawn, knight, bishop, rook, queen, king
    Plane 12:    side to move (1.0 = white to move)
    Plane 13:    white kingside castling rights
    Plane 14:    white queenside castling rights
    Plane 15:    black kingside castling rights
    Plane 16:    black queenside castling rights
    Plane 17:    halfmove clock, normalized by /100
    """
    piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP,
                   chess.ROOK, chess.QUEEN, chess.KING]

    planes = np.zeros((18, 8, 8), dtype=np.float32)

    for color in [chess.WHITE, chess.BLACK]:
        for i, piece_type in enumerate(piece_types):
            idx = i if color == chess.WHITE else i + 6
            for square in board.pieces(piece_type, color):
                row = 7 - chess.square_rank(square)
                col = chess.square_file(square)
                planes[idx, row, col] = 1.0

    planes[12, :, :] = 1.0 if board.turn == chess.WHITE else 0.0
    planes[13, :, :] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
    planes[14, :, :] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
    planes[15, :, :] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
    planes[16, :, :] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0
    planes[17, :, :] = board.halfmove_clock / 100.0

    return torch.from_numpy(planes)


def evaluate_position(net: torch.nn.Module, board: chess.Board) -> torch.Tensor:
    """Run the net on a board and return win/loss/draw probabilities.

    The model outputs log_softmax over [P(white wins), P(black wins), P(draw)],
    so we exponentiate to get back real probabilities.
    """
    tensor = board_to_tensor_full(board).unsqueeze(0)  # add batch dim -> (1,18,8,8)
    with torch.no_grad():
        log_probs = net(tensor)
    return torch.exp(log_probs).squeeze(0)  # (3,) -> [P(white), P(black), P(draw)]


def score_move(net: torch.nn.Module, board: chess.Board, mover_color: bool) -> float:
    """Score a resulting position from the perspective of the player who just moved.

    board.turn has already flipped to the opponent by the time this is called
    (the move has been pushed). mover_color is the color of the side that made
    the move, so we want that side's win probability minus the opponent's.
    """
    # Immediate, unambiguous outcomes don't need the network.
    if board.is_checkmate():
        # The side to move now (the opponent) is checkmated -> mover just won.
        return float("inf")
    if board.is_stalemate() or board.is_insufficient_material() or \
       board.can_claim_draw():
        return 0.0

    probs = evaluate_position(net, board)
    white_win, black_win, _draw = probs[0].item(), probs[1].item(), probs[2].item()
    if mover_color == chess.WHITE:
        return white_win - black_win
    else:
        return black_win - white_win


def search(net: torch.nn.Module, board: chess.Board):
    """Pick the legal move that maximizes the mover's win probability (1-ply)."""
    mover_color = board.turn
    best_eval = float("-inf")
    best_move = None

    for move in board.legal_moves:
        board.push(move)
        try:
            move_eval = score_move(net, board, mover_color)
        finally:
            board.pop()
        if move_eval > best_eval:
            best_eval = move_eval
            best_move = move

    print("eval:",best_eval*100)

    return best_move


def load_model(path: str = MODEL_PATH) -> torch.nn.Module:
    device = torch.device("cpu")
    net = model_module.Net().to(device)
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    net.eval()
    return net


class UCIEngine:
    def __init__(self):
        self.board = chess.Board()
        self.net = None

    def ensure_model_loaded(self):
        if self.net is None:
            self.net = load_model()

    def handle_uci(self):
        print(f"id name {ENGINE_NAME}")
        print(f"id author {ENGINE_AUTHOR}")
        print("uciok")
        sys.stdout.flush()

    def handle_isready(self):
        # Load the model here (can be slow) so "isready" only returns once we
        # are actually ready to search, per the UCI protocol.
        self.ensure_model_loaded()
        print("readyok")
        sys.stdout.flush()

    def handle_ucinewgame(self):
        self.board = chess.Board()

    def handle_position(self, tokens):
        # tokens is everything after "position", e.g.:
        # ["startpos", "moves", "e2e4", "e7e5"]
        # ["fen", "<fen field 1>", ... "<fen field 6>", "moves", ...]
        if not tokens:
            return

        idx = 0
        if tokens[idx] == "startpos":
            self.board = chess.Board()
            idx += 1
        elif tokens[idx] == "fen":
            idx += 1
            fen_parts = []
            while idx < len(tokens) and tokens[idx] != "moves":
                fen_parts.append(tokens[idx])
                idx += 1
            self.board = chess.Board(fen=" ".join(fen_parts))
        else:
            return

        if idx < len(tokens) and tokens[idx] == "moves":
            idx += 1
            for move_str in tokens[idx:]:
                self.board.push_uci(move_str)

    def handle_go(self, _tokens):
        # This engine does a simple 1-ply, model-scored search and ignores
        # time controls / depth / node limits given after "go".
        self.ensure_model_loaded()
        best_move = search(self.net, self.board)
        if best_move is None:
            print("bestmove 0000")
        else:
            print(f"bestmove {best_move.uci()}")
        sys.stdout.flush()

    def run(self):
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            tokens = line.split()
            cmd, rest = tokens[0], tokens[1:]

            if cmd == "uci":
                self.handle_uci()
            elif cmd == "isready":
                self.handle_isready()
            elif cmd == "ucinewgame":
                self.handle_ucinewgame()
            elif cmd == "position":
                self.handle_position(rest)
            elif cmd == "go":
                self.handle_go(rest)
            elif cmd == "stop":
                # No background search thread to interrupt in this simple
                # engine; nothing to do.
                pass
            elif cmd == "quit":
                break
            # Unknown commands are silently ignored, per UCI convention.


def main():
    UCIEngine().run()


if __name__ == "__main__":
    main()