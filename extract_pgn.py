#!/usr/bin/env python3
"""
CODED WITH AI
CODED WITH AI
AND NOT PROOFREAD
CODED WITH AI
CODED WITH AI

Extract all distinct chess positions from a (possibly huge) PGN file and
save them as FEN strings, one per line.


Usage:
    python extract_positions.py input.pgn output.txt
    python extract_positions.py input.pgn output.txt --full-fen
    python extract_positions.py input.pgn output.txt --include-start

CODED WITH AI
CODED WITH AI
AND NOT PROOFREAD
CODED WITH AI
CODED WITH AI
"""

import argparse
import sys
import time

try:
    import chess
    import chess.pgn
except ImportError:
    sys.exit("This script requires python-chess. Install it with: pip install chess")


def normalize_fen(board: "chess.Board", full_fen: bool) -> str:
    """Return the FEN string used as the dedup key.

    By default this drops the halfmove clock and fullmove number, since two
    games can reach the exact same position at different move numbers and
    we still want to treat that as one distinct position (a transposition).
    Pass --full-fen to keep the full FEN instead, which will make the same
    position reached at different move numbers count as different entries.
    """
    fen = board.fen()
    if full_fen:
        return fen
    parts = fen.split(" ")
    # parts: [board, side_to_move, castling, en_passant, halfmove, fullmove]
    return " ".join(parts[:4])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Path to the input .pgn file")
    parser.add_argument("output", help="Path to write distinct FEN strings to")
    parser.add_argument(
        "--full-fen",
        action="store_true",
        help="Keep the halfmove clock / fullmove number in the FEN "
        "(default: strip them so transpositions dedupe together)",
    )
    parser.add_argument(
        "--include-start",
        action="store_true",
        help="Also include the starting position in the output",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="Print a progress line every N games (default: 1000)",
    )
    args = parser.parse_args()

    seen = set()
    games_processed = 0
    games_failed = 0
    positions_written = 0
    start_time = time.time()

    with open(args.input, "r", encoding="utf-8", errors="replace") as pgn_file, open(
        args.output, "w", encoding="utf-8"
    ) as out_file:

        while True:
            try:
                game = chess.pgn.read_game(pgn_file)
            except Exception as e:
                games_failed += 1
                print(f"Warning: skipping a malformed game ({e})", file=sys.stderr)
                continue

            if game is None:
                break  # reached end of file

            board = game.board()

            if args.include_start:
                key = normalize_fen(board, args.full_fen)
                if key not in seen:
                    seen.add(key)
                    out_file.write(key + "\n")
                    positions_written += 1

            for move in game.mainline_moves():
                board.push(move)
                key = normalize_fen(board, args.full_fen)
                if key not in seen:
                    seen.add(key)
                    out_file.write(key + "\n")
                    positions_written += 1

            games_processed += 1
            if games_processed % args.progress_every == 0:
                elapsed = time.time() - start_time
                rate = games_processed / elapsed if elapsed > 0 else 0
                print(
                    f"{games_processed} games processed, "
                    f"{positions_written} distinct positions so far "
                    f"({rate:.0f} games/s, {elapsed:.1f}s elapsed)",
                    file=sys.stderr,
                )

    elapsed = time.time() - start_time
    print(
        f"\nDone. {games_processed} games processed "
        f"({games_failed} failed/skipped), "
        f"{positions_written} distinct positions written to {args.output} "
        f"({elapsed:.1f}s elapsed)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()