import torch
import chess
import random
import time
import numpy as np
import copy


def random_line(afile):
    line = next(afile)
    for num, aline in enumerate(afile, 2):
        if random.randrange(num):
            continue
        line = aline[:-1]
    return line

class training_board():
    def __init__(self):
        self.board = None

    def new_board(self):
        fen_string = random_line(open("data/data.txt",'r'))
        self.board = chess.Board(fen=fen_string)

    def board_to_tensor_full(self) -> torch.Tensor:
        self.new_board()
        piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP,
                    chess.ROOK, chess.QUEEN, chess.KING]
        
        planes = np.zeros((18, 8, 8), dtype=np.float32)
        
        for color in [chess.WHITE, chess.BLACK]:
            for i, piece_type in enumerate(piece_types):
                idx = i if color == chess.WHITE else i + 6
                for square in self.board.pieces(piece_type, color):
                    row = 7 - chess.square_rank(square)
                    col = chess.square_file(square)
                    planes[idx, row, col] = 1.0
        
        # Extra planes (constant-value across the 8x8 grid)
        planes[12, :, :] = 1.0 if self.board.turn == chess.WHITE else 0.0
        planes[13, :, :] = 1.0 if self.board.has_kingside_castling_rights(chess.WHITE) else 0.0
        planes[14, :, :] = 1.0 if self.board.has_queenside_castling_rights(chess.WHITE) else 0.0
        planes[15, :, :] = 1.0 if self.board.has_kingside_castling_rights(chess.BLACK) else 0.0
        planes[16, :, :] = 1.0 if self.board.has_queenside_castling_rights(chess.BLACK) else 0.0
        planes[17, :, :] = self.board.halfmove_clock / 100.0  # normalized
        
        return torch.from_numpy(planes)

    def test_position(self):
        board = copy.deepcopy(self.board)
        #white = 0
        #draw = 0
        #black = 0
        game_end = None
        while(game_end == None):
            try:
                board.push(random.choice(list(board.legal_moves)))
            except:
                return torch.Tensor([0,0,1])
            game_end = board.outcome()
        if(game_end.winner==True):
            return torch.Tensor([1,0,0])
            #white=1
        elif(game_end.winner==False):
            return torch.Tensor([0,1,0])
            #black=1
        else:
            return torch.Tensor([0,0,1])
            #draw=1
        #return torch.Tensor([white,black,draw])

#board = chess.Board(random_line(open("data/data.txt",'r')))
#print(board)
