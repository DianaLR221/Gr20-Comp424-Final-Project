"""v2"""
import gc
import math
import time

import numpy as np

import constants
from agents.agent import Agent
from helpers import (LINES, Move, check_endgame, check_move_validity, check_winner, copy_state,
                     execute_move, get_valid_moves, must_pass)
from store import register_agent

_clock = time.perf_counter

_UNIT = 256
_WIN_SCORE = 30000 * _UNIT
_INF = _WIN_SCORE + 1
_MATE_BAND = _WIN_SCORE - 200
_EVAL_CLIP = 10000 * _UNIT
_THREAT_PENALTY = 40
_CONTEMPT = 10
_REP_PENALTY = 10
_TT_CAP = 600000
# Hash table reference: https://github.com/AndyGrant/Ethereal/blob/master/src/transposition.c
# Cache quiet evaluations.
_EVAL_CACHE_CAP = 600000
_QUIESCENCE_PLIES = 4
_QUIESCENCE_PLY_GUARD = 40

# Tapered evaluation reference: https://github.com/AndyGrant/Ethereal/blob/master/src/evaluate.c
_WEIGHTS = (
    ("E1_open_two", 128, 128),
    ("E2_fork_square", 400, 400),
    ("E3_dead_three", 160, 160),
    ("E4a_large_line", 96, 96),
    ("E4b_fortress", 2400, 2400),
    ("E5_key_cell", 16, 16),
    ("E6a_reserve_large", 192, 64),
    ("E6b_reserve_other", 32, 32),
    ("E7_free_large", 96, 96),
    ("E8_mobility", 8, 16),
    ("E9_pinned", -160, -160),
    ("E10_buried", -48, -48),
    ("E11_battery", 48, 96),
    ("E12_tempo", 128, 128),
)


class SearchTimeout(BaseException):
    """The clock or the node limit ran out. A BaseException, so only the root catches it."""


# Bitboard reference: https://github.com/official-stockfish/Stockfish/blob/master/src/bitboard.h
class _Tables:
    """Tables that depend only on the board shape: lists for the search, numpy arrays for building tables."""

    def __init__(self):
        """Build popcounts, bit lists, line sets, move codes, move lists and search tables."""
        # Board configurations and occupation for the 16-cell board (2^16 = 65536 masks).
        boardConfigs = np.arange(65536, dtype=np.int64)
        occupCount = np.zeros(65536, dtype=np.int64)
        for i in range(16):
            occupCount += (boardConfigs >> i) & 1
        self.np_masks = boardConfigs
        self.np_bc = occupCount
        # One shared int object per value: the tables hold no ints of their own.
        self.np_ints = np.empty(65536, dtype=object)
        self.np_ints[:] = list(range(65536))
        self.BC = occupCount.tolist()
        self.NOT = self.np_ints[65535 ^ boardConfigs].tolist()

        bitObjects = {1 << i: self.np_ints[1 << i] for i in range(16)}
        # Each board configuration mask and its occupied cells.
        cellConfig = [()] * 65536
        for mask in range(1, 65536):
            ls1b = mask & -mask
            cellConfig[mask] = (bitObjects[ls1b],) + cellConfig[mask ^ ls1b]
        self.BITS = cellConfig

        # Masks for the 10 winning lines. The number for a cell is 4 * row + column.
        self.line_masks = [sum(1 << (4 * row + col) for row, col in lineCells) for lineCells in LINES[4]]
        # Line set masks: 2^10 = 1024 sets of lines; cells on 1 or 2 lines of a set.
        onLine = [0] * 1024
        on2Lines = [0] * 1024
        for lineSet in range(1, 1024):
            ls1b = lineSet & -lineSet
            remaining = lineSet ^ ls1b
            # Cells of the lowest line (line number = bit_length() - 1).
            lowestCells = self.line_masks[ls1b.bit_length() - 1]
            onLine[lineSet] = onLine[remaining] | lowestCells
            on2Lines[lineSet] = on2Lines[remaining] | (onLine[remaining] & lowestCells)
        self.LS1 = onLine
        self.LS2 = on2Lines
        # Cells on every line of a set; OFF_COMMON holds the other cells.
        onAllLines = [65535] * 1024
        for lineSet in range(1, 1024):
            ls1b = lineSet & -lineSet
            onAllLines[lineSet] = onAllLines[lineSet ^ ls1b] & self.line_masks[ls1b.bit_length() - 1]
        self.OFF_COMMON = [65535 ^ mask for mask in onAllLines]

        # Move codes: 3 sizes x (reserve + 16 sources) x 16 destinations = 816.
        sizeMask, srcMask, destMask, xMask, kindMask = [0] * 816, [0] * 816, [0] * 816, [0] * 816, [0] * 816
        # Effect of a move on the key of a position, for both players.
        keyChange = [[0] * 816, [0] * 816]
        # Turn a move into the referee's format: (source cell, destination cell, size).
        decode = [None] * 816
        for size in range(3):
            # -1 represents the reserve.
            for src in range(-1, 16):
                for dest in range(16):
                    # How a move is encoded.
                    code = 272 * size + 16 * (src + 1) + dest
                    srcCellMask = 0 if src < 0 else 1 << src
                    destCellMask = 1 << dest
                    sizeMask[code] = size
                    srcMask[code] = srcCellMask
                    destMask[code] = destCellMask
                    # Take the piece off the old cell and put it on the new cell.
                    xMask[code] = srcCellMask ^ destCellMask
                    # Move kind: 0 for a board move, size + 1 for a placement.
                    kindMask[code] = 0 if srcCellMask else size + 1
                    # The key holds the 3 size planes of player 1, then the 3 of player 2.
                    keyChange[0][code] = (srcCellMask ^ destCellMask) << (16 * size)
                    keyChange[1][code] = (srcCellMask ^ destCellMask) << (16 * (size + 3))
                    decode[code] = (None if src < 0 else (src // 4, src % 4), (dest // 4, dest % 4), size)
        self.MSZ, self.MSRC, self.MDST, self.MX, self.XK = sizeMask, srcMask, destMask, xMask, keyChange
        self.MKIND = kindMask
        self.DECODE = decode

        # Move lists by destination mask, split into two bytes: two lookups per list.
        codes = list(range(816))

        def byte_tables(base):
            """Move lists for one size and source, indexed by one byte of the destination mask."""
            # lo: move lists to cells 0-7, hi: to cells 8-15 (2^8 = 256 byte masks).
            lo = [()] * 256
            hi = [()] * 256
            for byteMask in range(1, 256):
                ls1b = byteMask & -byteMask
                # Index of the ls1b cell within the half-table.
                i = ls1b.bit_length() - 1
                lo[byteMask] = (codes[base + i],) + lo[byteMask ^ ls1b]
                hi[byteMask] = (codes[base + 8 + i],) + hi[byteMask ^ ls1b]
            return lo, hi

        # Half-tables of the placement moves of each size.
        self.PLACE = [byte_tables(272 * size) for size in range(3)]
        # Half-tables of the board moves of each size from each source cell.
        self.BOARD = [{1 << src: byte_tables(272 * size + 16 * (src + 1)) for src in range(16)}
                      for size in range(3)]

        # Late move reductions: LMR[depth][i] = int(0.7844 + ln(depth) * ln(i) / 2.4696).
        logs = [0.0] + [math.log(i) for i in range(1, 200)]
        lmrRows = [[0] * 200]
        for depth in range(1, 64):
            logDepth = logs[depth]
            lmrRows.append([0] + [int(0.7844 + logDepth * logs[i] / 2.4696) for i in range(1, 200)])
        lmrRows.extend([lmrRows[63]] * 64)
        self.LMR = lmrRows
        self.HISTORY_BONUS = [0] + [16 * depth * depth + 128 * (depth - 1) for depth in range(1, 128)]


# Bitboard reference: https://github.com/PascalPons/connect4/blob/master/Position.hpp
class _LiveTables:
    """Tables for one obstacle position. Only live lines (lines without the obstacle) are used."""

    def __init__(self, tables, free):
        """Build the line tables, cell values and move priors for the free cells `free`."""
        boardConfig, occupCount = tables.np_masks, tables.np_bc
        # Which cell completes a line of the mask.
        complete = np.zeros(65536, dtype=np.int64)
        # 1 if the mask holds a complete line.
        win = np.zeros(65536, dtype=np.int64)
        # Live lines with 2 cells of the mask, and with 3 cells.
        lHas2 = np.zeros(65536, dtype=np.int64)
        lHas3 = np.zeros(65536, dtype=np.int64)
        # Live lines with at least one cell of the mask.
        touch = np.zeros(65536, dtype=np.int64)
        # Live lines through each cell.
        live1cell = {1 << i: 0 for i in range(16)}
        # Value of a cell: how many live lines pass through it.
        cellValue = [0] * 16
        # The set of live lines.
        live = 0
        for index, line in enumerate(tables.line_masks):
            # Skip a line with the obstacle on it.
            if line & free != line:
                continue
            live |= 1 << index
            # Cells shared between every configuration and this line.
            lineIntersect = boardConfig & line
            # How many cells of each configuration are on this line.
            count = occupCount[lineIntersect]
            win |= count == 4
            lHas2 |= (count == 2).astype(np.int64) << index
            lHas3 |= (count == 3).astype(np.int64) << index
            touch |= (count > 0).astype(np.int64) << index
            # When 3 cells of the line are in the mask, which cell is missing.
            complete |= np.where(count == 3, line ^ lineIntersect, 0)
            for i in range(16):
                if line >> i & 1:
                    live1cell[1 << i] |= 1 << index
                    cellValue[i] += 1
        # Store the arrays as lists.
        self.LIVE = live
        self.NLIVE = bin(live).count("1")
        sharedInts = tables.np_ints
        self.COMPLETE = sharedInts[complete].tolist()
        self.WIN = win.tolist()
        self.L2 = sharedInts[lHas2].tolist()
        self.L3 = sharedInts[lHas3].tolist()
        # Live lines with no cell of the mask.
        self.NOTOUCH = sharedInts[live ^ touch].tolist()
        # How many live lines have a cell of the mask.
        self.TC = occupCount[touch].tolist()
        self.LOF = live1cell
        # The position value of a set of cells: the sum of its cell values.
        valSum = np.zeros(65536, dtype=np.int64)
        for i in range(16):
            valSum += ((boardConfig >> i) & 1) * cellValue[i]
        # Values scaled by piece size: small 2, medium 3, large 6.
        self.VS = (2 * valSum).tolist()
        self.VM = (3 * valSum).tolist()
        self.VL = (6 * valSum).tolist()
        # The free cells outside the mask.
        self.FN = sharedInts[free & (65535 ^ boardConfig)].tolist()
        # How many free cells are outside the mask, and how many live lines have 3 cells of it.
        self.FREE_COUNT = occupCount[free & (65535 ^ boardConfig)].tolist()
        self.THREE_COUNT = occupCount[lHas3].tolist()
        # Rough move prior: larger pieces on busier cells first, placements before board moves.
        priority = [0] * 816
        for code in range(816):
            size, srcCellMask, destCellMask = tables.MSZ[code], tables.MSRC[code], tables.MDST[code]
            priority[code] = (size + 1) * cellValue[destCellMask.bit_length() - 1] * 4 \
                - (8 if srcCellMask else 0)
        self.PRIOR = priority


def _make_engine(tables, live, start_counts, config):
    """Build search functions and tables for one game setup."""
    BC, NOT, BITS, LS1, LS2, OFF_COMMON = tables.BC, tables.NOT, tables.BITS, tables.LS1, tables.LS2, \
        tables.OFF_COMMON
    MSZ, MSRC, MDST, MX, XK, MKIND = tables.MSZ, tables.MSRC, tables.MDST, tables.MX, tables.XK, tables.MKIND
    PLACE_L, PLACE_M, PLACE_S = tables.PLACE[2], tables.PLACE[1], tables.PLACE[0]
    PLACE_L_LO, PLACE_L_HI = PLACE_L
    PLACE_M_LO, PLACE_M_HI = PLACE_M
    PLACE_S_LO, PLACE_S_HI = PLACE_S
    BOARD_L, BOARD_M, BOARD_S = tables.BOARD[2], tables.BOARD[1], tables.BOARD[0]
    LMR, HISTORY_BONUS = tables.LMR, tables.HISTORY_BONUS
    COMPLETE, WIN, L2, L3 = live.COMPLETE, live.WIN, live.L2, live.L3
    NOTOUCH, TC, LOF, NLIVE = live.NOTOUCH, live.TC, live.LOF, live.NLIVE
    VS, VM, VL, FN, PRIOR, FREE_COUNT, THREE_COUNT = live.VS, live.VM, live.VL, live.FN, live.PRIOR, \
        live.FREE_COUNT, live.THREE_COUNT
    start_small, start_medium, start_large = start_counts
    # By count on the board: 1 if one is still in hand; for larges, the count plus that 1.
    SMALL_IN_HAND = [1 if count < start_small else 0 for count in range(17)]
    MEDIUM_IN_HAND = [1 if count < start_medium else 0 for count in range(17)]
    LARGE_SOURCES = [count + (1 if count < start_large else 0) for count in range(17)]

    WIN_SCORE, INF, MATE_BAND = _WIN_SCORE, _INF, _MATE_BAND
    EVAL_CLIP = _EVAL_CLIP
    NEG_CLIP = -_EVAL_CLIP
    NEG_BAND = -_MATE_BAND
    THREAT_PENALTY = config["threat_penalty"] * _UNIT
    weights = config["weights"]
    WEIGHT_ROWS = [tuple(weight[1] * phase + weight[2] * (16 - phase) for weight in weights)
                   for phase in range(17)]

    use_tt, use_lmr, use_pvs = config["use_tt"], config["use_lmr"], config["use_pvs"]
    use_mdp, use_ext, use_lmp = config["use_mdp"], config["use_ext"], config["use_lmp"]
    use_ab, tt_exact = config["use_ab"], config["tt_exact"]
    use_hist, use_kill = config["use_hist"], config["use_kill"]
    quiescence_limit = -config["q_plies"] if config["use_qs"] else 0
    quiescence_guard = config["q_guard"]
    tt_cap = config["tt_cap"]
    LMP_LIMIT = config["lmp_limits"]

    TT = [{} for _ in range(102)]
    KILLER1 = [-1] * 102
    KILLER2 = [-1] * 102
    HISTORY = [list(PRIOR), list(PRIOR)]
    HISTORY_KEY = [HISTORY[0].__getitem__, HISTORY[1].__getitem__]
    repeat_penalty = config["rep_penalty"] * _UNIT
    played_positions = {}

    CELL_INDEX = {1 << i: i for i in range(16)}
    SOURCE_OFFSET = {1 << i: 16 * (i + 1) for i in range(16)}
    NO_CACHE = {}
    EVAL_CACHE = [{}, {}]
    node_budget = 64
    nodes_done = 0
    deadline = 0.0
    node_cap = 0
    root_ply = 0
    draw_score = 0
    fault_at = 0
    fault_error = RuntimeError
    cuts = 0
    first_cuts = 0
    lowest_ply = 0

    def check_time():
        """Every 64 nodes: stop at the deadline or node cap; early in a step, clear tables past their cap."""
        nonlocal node_budget, nodes_done
        nodes_done += 64
        node_budget = 64
        if _clock() > deadline or nodes_done >= node_cap:
            raise SearchTimeout
        # Trim early in a step only: freeing a full table can take long on a busy CPU.
        if not nodes_done & 4095 and _clock() < deadline - 0.2:
            if sum(map(len, TT)) > tt_cap:
                for table in TT:
                    table.clear()
            if len(EVAL_CACHE[0]) + len(EVAL_CACHE[1]) > _EVAL_CACHE_CAP:
                EVAL_CACHE[0].clear()
                EVAL_CACHE[1].clear()
        if fault_at and nodes_done >= fault_at:
            raise fault_error("fault injected into the search")

    def can_win_now(our_small, our_medium, our_large, their_small, their_medium, their_large, win_cells,
                    our_tops, their_tops, large_targets):
        """Check for a win in one move from a nonterminal position."""
        if BC[our_large] < start_large:
            return True
        their_win_cells = COMPLETE[their_tops]
        our_threes = L3[our_tops]
        # A large off the common cells of our lines through dest wins by moving there.
        good_movers = our_large & NOT[their_win_cells] if their_win_cells else our_large
        if good_movers:
            for dest in BITS[win_cells]:
                if good_movers & OFF_COMMON[our_threes & LOF[dest]]:
                    return True
        # A piece from the hand wins if it fits on a win cell.
        medium_blocked = our_large | their_large | our_medium | their_medium
        medium_targets = FN[medium_blocked]
        medium_win_cells = win_cells & medium_targets
        small_win_cells = 0
        if medium_win_cells:
            if BC[our_medium] < start_medium:
                return True
            small_win_cells = medium_win_cells & FN[medium_blocked | our_small | their_small]
            if small_win_cells and BC[our_small] < start_small:
                return True
        our_medium_tops = our_medium & large_targets
        not_their_win_cells = NOT[their_win_cells]
        no_medium = NOT[our_medium | their_medium]
        our_on_ours = (our_large & (our_medium | (our_small & no_medium))) | (our_medium_tops & our_small)
        our_on_theirs = (our_large & (their_medium | (their_small & no_medium))) \
            | (our_medium_tops & their_small)
        for dest in BITS[win_cells]:
            # Board moves: the lift must not empty a cell of the new line or reveal their line.
            movers = our_large
            if dest & medium_win_cells:
                movers |= our_medium_tops
                if dest & small_win_cells:
                    movers |= our_small & medium_targets
            good_movers = movers & OFF_COMMON[our_threes & LOF[dest]]
            if good_movers & not_their_win_cells:
                return True
            for src in BITS[movers & (good_movers | our_on_ours)]:
                if src & their_win_cells and src & our_on_theirs:
                    their_tops_after = their_tops | src
                    if dest & their_tops_after:
                        their_tops_after ^= dest
                    if WIN[their_tops_after]:
                        continue
                return True
        return False

    def defences(our_small, our_medium, our_large, their_small, their_medium, their_large, our_tops,
                 their_tops, their_win_cells, large_targets, medium_targets, our_medium_tops, our_small_tops,
                 their_medium_tops, their_small_tops):
        """Yield moves that stop an immediate loss, when we have no immediate win."""
        small_targets = FN[our_medium | their_medium | our_large | their_large | our_small | their_small]
        no_medium = NOT[our_medium | their_medium]
        ours_under_large = our_medium | (our_small & no_medium)
        theirs_under_large = their_medium | (their_small & no_medium)
        our_on_ours = (our_large & ours_under_large) | (our_medium_tops & our_small)
        our_on_theirs = (our_large & theirs_under_large) | (our_medium_tops & their_small)
        they_place_large = BC[their_large] < start_large
        they_place_medium = BC[their_medium] < start_medium
        they_place_small = BC[their_small] < start_small
        their_threes = L3[their_tops]
        # Cells where a move can stop each win: the line's cell or a completing move's source.
        relevant = 65535
        for win_cells in BITS[their_win_cells & large_targets]:
            relevant_here = LS1[their_threes & LOF[win_cells]]
            if not (they_place_large or (they_place_medium and win_cells & medium_targets)
                    or (they_place_small and win_cells & small_targets)):
                movers = their_large
                if win_cells & medium_targets:
                    movers |= their_medium_tops
                    if win_cells & small_targets:
                        movers |= their_small_tops
                their_on_theirs = (their_large & theirs_under_large) | (their_medium_tops & their_small)
                their_on_ours = (their_large & ours_under_large) | (their_medium_tops & our_small)
                completing_movers = movers & (OFF_COMMON[their_threes & LOF[win_cells]] | their_on_theirs)
                extra_cells = completing_movers & NOT[their_on_ours]
                for src in BITS[completing_movers & their_on_ours]:
                    tops_after = our_tops | src
                    if win_cells & tops_after:
                        tops_after ^= win_cells
                    if WIN[tops_after]:
                        continue
                    extra_cells |= src | LS1[LOF[src]]
                if not extra_cells:
                    continue
                relevant_here |= extra_cells
            relevant &= relevant_here
        # Check each candidate exactly, per destination, largest piece first.
        have_large = BC[our_large] < start_large
        have_medium = BC[our_medium] < start_medium
        have_small = BC[our_small] < start_small
        for dest in BITS[relevant & large_targets]:
            their_tops_after = their_tops ^ dest if dest & their_tops else their_tops
            their_win_cells_after = COMPLETE[their_tops_after]
            new_large_targets = large_targets ^ dest
            new_tops = our_tops | dest
            if their_win_cells_after:
                win_cells = their_win_cells_after & new_large_targets
                if win_cells \
                        and (they_place_large
                             or can_win_now(their_small, their_medium, their_large, our_small, our_medium,
                                            our_large | dest, win_cells, their_tops_after, new_tops,
                                            new_large_targets)):
                    continue
            cell = CELL_INDEX[dest]
            if have_large:
                yield 544 + cell
            for src in BITS[our_large]:
                tops_after = their_tops_after
                their_win_cells_lift = their_win_cells_after
                if src & our_on_theirs:
                    tops_after = their_tops_after | src
                    if WIN[tops_after]:
                        continue
                    their_win_cells_lift = COMPLETE[tops_after]
                if their_win_cells_lift:
                    targets_after_lift = new_large_targets | src
                    win_cells = their_win_cells_lift & targets_after_lift
                    if win_cells \
                            and (they_place_large
                                 or can_win_now(their_small, their_medium, their_large, our_small, our_medium,
                                                our_large ^ src ^ dest, win_cells, tops_after,
                                                (our_tops if src & our_on_ours else our_tops ^ src) | dest,
                                                targets_after_lift)):
                        continue
                yield 544 + SOURCE_OFFSET[src] + cell
            if dest & medium_targets:
                if their_win_cells_after:
                    win_cells = their_win_cells_after & large_targets
                    if win_cells \
                            and (they_place_large
                                 or can_win_now(their_small, their_medium, their_large, our_small,
                                                our_medium | dest, our_large, win_cells, their_tops_after,
                                                new_tops, large_targets)):
                        continue
                if have_medium:
                    yield 272 + cell
                for src in BITS[our_medium_tops]:
                    tops_after = their_tops_after
                    their_win_cells_lift = their_win_cells_after
                    if src & our_on_theirs:
                        tops_after = their_tops_after | src
                        if WIN[tops_after]:
                            continue
                        their_win_cells_lift = COMPLETE[tops_after]
                    if their_win_cells_lift:
                        win_cells = their_win_cells_lift & large_targets
                        if win_cells \
                                and (they_place_large
                                     or can_win_now(their_small, their_medium, their_large, our_small,
                                                    our_medium ^ src ^ dest, our_large, win_cells, tops_after,
                                                    (our_tops if src & our_on_ours else our_tops ^ src)
                                                    | dest, large_targets)):
                            continue
                    yield 272 + SOURCE_OFFSET[src] + cell
                # Smalls: nothing is under a small, and an empty cell covers nothing.
                if dest & small_targets:
                    if their_win_cells_after:
                        win_cells = their_win_cells_after & large_targets
                        if win_cells \
                                and (they_place_large
                                     or can_win_now(their_small, their_medium, their_large, our_small | dest,
                                                    our_medium, our_large, win_cells, their_tops_after,
                                                    new_tops, large_targets)):
                            continue
                    if have_small:
                        yield cell
                    for src in BITS[our_small_tops]:
                        if their_win_cells_after:
                            win_cells = their_win_cells_after & large_targets
                            if win_cells \
                                    and (they_place_large
                                         or can_win_now(their_small, their_medium, their_large,
                                                        our_small ^ src ^ dest, our_medium, our_large,
                                                        win_cells, their_tops_after, (our_tops ^ src) | dest,
                                                        large_targets)):
                                continue
                        yield SOURCE_OFFSET[src] + cell

    def no_defence_score(our_small, our_medium, our_large, their_small, their_medium, their_large, ply):
        """Score a threatened position with no defence."""
        large_blocked = our_large | their_large
        medium_blocked = large_blocked | our_medium | their_medium
        if (BC[our_large] < start_large) or (BC[our_medium] < start_medium and FN[medium_blocked]) \
                or (BC[our_small] < start_small and FN[medium_blocked | our_small | their_small]):
            return -(WIN_SCORE - ply - 2)
        for move in legal_moves(our_small, our_medium, our_large, their_small, their_medium, their_large):
            if not reveals_their_line(move, our_small, our_medium, our_large, their_small, their_medium,
                                      their_large):
                return -(WIN_SCORE - ply - 2)
        return -(WIN_SCORE - ply - 1)

    def reveals_their_line(move, our_small, our_medium, our_large, their_small, their_medium, their_large):
        """True if this move uncovers a line of theirs."""
        size = MSZ[move]
        x_mask = MX[move]
        if size == 2:
            our_large ^= x_mask
        elif size == 1:
            our_medium ^= x_mask
        else:
            our_small ^= x_mask
        large_blocked = our_large | their_large
        medium_blocked = large_blocked | our_medium | their_medium
        return WIN[their_large | (their_medium & FN[large_blocked]) | (their_small & FN[medium_blocked])] != 0

    def legal_moves(our_small, our_medium, our_large, their_small, their_medium, their_large):
        """Every legal move code for us, placements first (moves that reveal a line included)."""
        large_blocked = our_large | their_large
        medium_blocked = large_blocked | our_medium | their_medium
        large_targets = FN[large_blocked]
        medium_targets = FN[medium_blocked]
        small_targets = FN[medium_blocked | our_small | their_small]
        moves = []
        if BC[our_small] < start_small:
            moves += PLACE_S_LO[small_targets & 255]
            moves += PLACE_S_HI[small_targets >> 8]
        if BC[our_medium] < start_medium:
            moves += PLACE_M_LO[medium_targets & 255]
            moves += PLACE_M_HI[medium_targets >> 8]
        if BC[our_large] < start_large:
            moves += PLACE_L_LO[large_targets & 255]
            moves += PLACE_L_HI[large_targets >> 8]
        low_byte = small_targets & 255
        high_byte = small_targets >> 8
        for src in BITS[our_small & medium_targets]:
            source_tables = BOARD_S[src]
            moves += source_tables[0][low_byte]
            moves += source_tables[1][high_byte]
        low_byte = medium_targets & 255
        high_byte = medium_targets >> 8
        for src in BITS[our_medium & large_targets]:
            source_tables = BOARD_M[src]
            moves += source_tables[0][low_byte]
            moves += source_tables[1][high_byte]
        low_byte = large_targets & 255
        high_byte = large_targets >> 8
        for src in BITS[our_large]:
            source_tables = BOARD_L[src]
            moves += source_tables[0][low_byte]
            moves += source_tables[1][high_byte]
        return moves

    def moves_to_cells(dest_cells, have_large, have_medium, have_small, our_large, our_medium_tops,
                       our_small_tops, large_targets, medium_targets, small_targets, our_on_theirs, pinned,
                       their_tops, history_key):
        """Moves onto dest_cells that reveal no opponent line; lifts off their pieces come last."""
        moves = []
        late_moves = []
        size_cells = dest_cells & large_targets
        if size_cells:
            low_byte = size_cells & 255
            high_byte = size_cells >> 8
            if have_large:
                moves += PLACE_L_LO[low_byte]
                moves += PLACE_L_HI[high_byte]
            for src in BITS[our_large]:
                source_tables = BOARD_L[src]
                if src & our_on_theirs:
                    if src & pinned:
                        late_moves += safe_lifts(544, src, size_cells, their_tops)
                    else:
                        late_moves += source_tables[0][low_byte]
                        late_moves += source_tables[1][high_byte]
                else:
                    moves += source_tables[0][low_byte]
                    moves += source_tables[1][high_byte]
        size_cells = dest_cells & medium_targets
        if size_cells:
            low_byte = size_cells & 255
            high_byte = size_cells >> 8
            if have_medium:
                moves += PLACE_M_LO[low_byte]
                moves += PLACE_M_HI[high_byte]
            for src in BITS[our_medium_tops]:
                source_tables = BOARD_M[src]
                if src & our_on_theirs:
                    if src & pinned:
                        late_moves += safe_lifts(272, src, size_cells, their_tops)
                    else:
                        late_moves += source_tables[0][low_byte]
                        late_moves += source_tables[1][high_byte]
                else:
                    moves += source_tables[0][low_byte]
                    moves += source_tables[1][high_byte]
        size_cells = dest_cells & small_targets
        if size_cells:
            low_byte = size_cells & 255
            high_byte = size_cells >> 8
            if have_small:
                moves += PLACE_S_LO[low_byte]
                moves += PLACE_S_HI[high_byte]
            for src in BITS[our_small_tops]:
                source_tables = BOARD_S[src]
                moves += source_tables[0][low_byte]
                moves += source_tables[1][high_byte]
        if len(moves) > 1:
            moves.sort(key=history_key, reverse=True)
        if late_moves:
            if len(late_moves) > 1:
                late_moves.sort(key=history_key, reverse=True)
            moves += late_moves
        return moves

    def safe_lifts(size_base, src, dest_cells, their_tops):
        """Moves of the piece on src (it covers their piece) to dest_cells that reveal no line of theirs."""
        their_tops_lifted = their_tops | src
        src_offset = 16 * src.bit_length()
        return [size_base + src_offset + dest.bit_length() - 1 for dest in BITS[dest_cells]
                if not WIN[their_tops_lifted ^ dest if dest & their_tops_lifted else their_tops_lifted]]

    def killer_is_legal(move, our_small, our_medium, our_large, our_medium_tops, our_small_tops,
                        large_targets, medium_targets, small_targets, their_win_cells):
        """True if a killer from another position is legal here. A source on their win cells is refused."""
        src = MSRC[move]
        if src & their_win_cells:
            return False
        size = MSZ[move]
        if size == 2:
            return MDST[move] & large_targets and (src & our_large if src else BC[our_large] < start_large)
        if size == 1:
            return MDST[move] & medium_targets \
                and (src & our_medium_tops if src else BC[our_medium] < start_medium)
        return MDST[move] & small_targets and (src & our_small_tops if src else BC[our_small] < start_small)

    def update_history(history, move, depth, tried):
        """History with gravity: the cutoff move gains a bonus, the moves tried before it lose one."""
        bonus = HISTORY_BONUS[depth]
        value = history[move]
        history[move] = value + bonus - ((value - PRIOR[move]) * bonus >> 14)
        for tried_move in tried:
            value = history[tried_move]
            history[tried_move] = value - bonus - ((value - PRIOR[tried_move]) * bonus >> 14)

    # Expand only defensive replies.
    def quiescence_defences(our_small, our_medium, our_large, their_small, their_medium, their_large, depth,
                            alpha, beta, ply, key, our_tops, their_tops, their_win_cells, large_targets,
                            medium_targets, our_medium_tops, our_small_tops, their_medium_tops,
                            their_small_tops):
        """Threatened leaf node: search only the defences, within the quiescence limits."""
        nonlocal node_budget
        if use_mdp and (alpha <= NEG_BAND or beta >= MATE_BAND):
            score = ply + 1 - WIN_SCORE
            if alpha < score:
                alpha = score
            score = WIN_SCORE - ply - 2
            if beta > score:
                beta = score
            if alpha >= beta:
                return alpha
        best_score = -INF
        child_depth = depth - 1
        child_ply = ply + 1
        key_change = XK[ply & 1]
        cached = (EVAL_CACHE[child_ply & 1] if child_ply <= 88 else NO_CACHE).get
        for move \
                in defences(our_small, our_medium, our_large, their_small, their_medium, their_large,
                            our_tops, their_tops, their_win_cells, large_targets, medium_targets,
                            our_medium_tops, our_small_tops, their_medium_tops, their_small_tops):
            child_key = key ^ key_change[move]
            # A quiet child is evaluated here, from their side (the quiescence evaluation).
            score = cached(child_key)
            if score is None:
                size = MSZ[move]
                x_mask = MX[move]
                if size == 2:
                    score = -quiescence(their_small, their_medium, their_large, our_small, our_medium,
                                        our_large ^ x_mask, child_depth, -beta, -alpha, child_ply, child_key)
                elif size == 1:
                    score = -quiescence(their_small, their_medium, their_large, our_small,
                                        our_medium ^ x_mask, our_large, child_depth, -beta, -alpha, child_ply,
                                        child_key)
                else:
                    score = -quiescence(their_small, their_medium, their_large, our_small ^ x_mask,
                                        our_medium, our_large, child_depth, -beta, -alpha, child_ply,
                                        child_key)
            else:
                node_budget -= 1
                if not node_budget:
                    check_time()
                score = child_ply + 1 - WIN_SCORE if score == WIN_SCORE else -score
            if score > best_score:
                best_score = score
                if score > alpha:
                    if score >= beta and use_ab:
                        break
                    if use_ab:
                        alpha = score
        if best_score == -INF:
            return no_defence_score(our_small, our_medium, our_large, their_small, their_medium, their_large,
                                    ply)
        return best_score

    def quiescence(our_small, our_medium, our_large, their_small, their_medium, their_large, depth, alpha,
                   beta, ply, key):
        """Leaf node (depth <= 0): static evaluation when quiet; when threatened, search only the defences.
        Quiet scores up to ply 88 are cached in EVAL_CACHE (WIN_SCORE marks a win in one)."""
        nonlocal node_budget
        node_budget -= 1
        if not node_budget:
            check_time()
        if ply >= 100:
            return draw_score
        large_blocked = our_large | their_large
        medium_blocked = large_blocked | our_medium | their_medium
        large_targets = FN[large_blocked]
        medium_targets = FN[medium_blocked]
        our_medium_tops = our_medium & large_targets
        their_medium_tops = their_medium & large_targets
        our_small_tops = our_small & medium_targets
        their_small_tops = their_small & medium_targets
        our_tops = our_large | our_medium_tops | our_small_tops
        their_tops = their_large | their_medium_tops | their_small_tops
        our_win_cells = COMPLETE[our_tops]
        their_win_cells = COMPLETE[their_tops]
        penalty = 0
        if our_win_cells or their_win_cells:
            win_cells = our_win_cells & large_targets
            if win_cells \
                    and can_win_now(our_small, our_medium, our_large, their_small, their_medium, their_large,
                                    win_cells, our_tops, their_tops, large_targets):
                if ply <= 88:
                    EVAL_CACHE[ply & 1][key] = WIN_SCORE
                return WIN_SCORE - ply - 1
            win_cells = their_win_cells & large_targets
            if win_cells and ply < 99 \
                    and can_win_now(their_small, their_medium, their_large, our_small, our_medium, our_large,
                                    win_cells, their_tops, our_tops, large_targets):
                if depth > quiescence_limit and ply - root_ply < quiescence_guard:
                    return quiescence_defences(our_small, our_medium, our_large, their_small, their_medium,
                                               their_large, depth, alpha, beta, ply, key, our_tops,
                                               their_tops, their_win_cells, large_targets, medium_targets,
                                               our_medium_tops, our_small_tops, their_medium_tops,
                                               their_small_tops)
                penalty = THREAT_PENALTY
        # Static evaluation (features E1-E12) from our side.
        bit_count = BC
        n_our_small = bit_count[our_small]
        n_our_medium = bit_count[our_medium]
        n_our_large = bit_count[our_large]
        n_their_small = bit_count[their_small]
        n_their_medium = bit_count[their_medium]
        n_their_large = bit_count[their_large]
        (w_open_two, w_fork, w_dead_three, w_large_line, w_fortress, w_key_cell, w_reserve_large,
         w_reserve_other, w_free_large, w_mobility, w_pinned, w_buried, w_battery,
         w_tempo) = WEIGHT_ROWS[16 - n_our_small - n_our_medium - n_our_large - n_their_small - n_their_medium
                                - n_their_large]
        no_medium = NOT[our_medium | their_medium]
        ours_under_large = our_medium | (our_small & no_medium)
        theirs_under_large = their_medium | (their_small & no_medium)
        our_large_on_theirs = our_large & theirs_under_large
        their_large_on_ours = their_large & ours_under_large
        our_free_large = our_large ^ our_large_on_theirs
        their_free_large = their_large ^ their_large_on_ours
        blocks_ours = their_large
        blocks_theirs = our_large
        dead_threes = 0
        pinned_term = 0
        if their_win_cells:
            # Their threes (dead in a quiet position) and our tops pinned on their win cells.
            pins = their_win_cells & (our_large_on_theirs | (our_medium_tops & their_small))
            dead_threes = -THREE_COUNT[their_tops]
            if pins:
                dead_threes -= bit_count[pins]
                pinned_term = bit_count[pins & our_medium_tops] + 2 * bit_count[pins & our_large]
                if n_our_large >= start_large and not our_large ^ (our_large & pins):
                    blocks_ours |= their_medium_tops
                    if n_our_medium >= start_medium and not our_medium_tops ^ (our_medium_tops & pins):
                        blocks_ours |= their_small_tops
            our_free_large &= NOT[their_win_cells]
        if our_win_cells:
            pins = our_win_cells & (their_large_on_ours | (their_medium_tops & our_small))
            dead_threes += THREE_COUNT[our_tops]
            if pins:
                dead_threes += bit_count[pins]
                pinned_term -= bit_count[pins & their_medium_tops] + 2 * bit_count[pins & their_large]
                if n_their_large >= start_large and not their_large ^ (their_large & pins):
                    blocks_theirs |= our_medium_tops
                    if n_their_medium >= start_medium and not their_medium_tops ^ (their_medium_tops & pins):
                        blocks_theirs |= our_small_tops
            their_free_large &= NOT[our_win_cells]
        our_twos = L2[our_tops] & NOTOUCH[blocks_ours]
        their_twos = L2[their_tops] & NOTOUCH[blocks_theirs]
        fork_term = 0
        forks = LS2[our_twos]
        if forks:
            forks &= NOT[our_tops]
            if forks and (n_our_large < start_large or our_free_large):
                fork_term = 2 * bit_count[forks]
        forks = LS2[their_twos]
        if forks:
            forks &= NOT[their_tops]
            if forks and (n_their_large < start_large or their_free_large):
                fork_term -= bit_count[forks]
        our_large_lines = TC[our_large]
        their_large_lines = TC[their_large]
        score = (w_open_two * (bit_count[our_twos] - bit_count[their_twos]) + w_fork * fork_term
                 + w_dead_three * dead_threes + w_large_line * (our_large_lines - their_large_lines)
                 + w_key_cell * (VS[our_small_tops] + VM[our_medium_tops] + VL[our_large]
                                 - VS[their_small_tops] - VM[their_medium_tops] - VL[their_large])
                 + w_reserve_large * (n_their_large - n_our_large)
                 + w_reserve_other * (n_their_small + n_their_medium - n_our_small - n_our_medium)
                 + w_free_large * (bit_count[our_free_large] - bit_count[their_free_large])
                 + w_mobility
                 * ((SMALL_IN_HAND[n_our_small] + bit_count[our_small_tops] - SMALL_IN_HAND[n_their_small]
                     - bit_count[their_small_tops]) * FREE_COUNT[medium_blocked | our_small | their_small]
                    + (MEDIUM_IN_HAND[n_our_medium] + bit_count[our_medium_tops]
                       - MEDIUM_IN_HAND[n_their_medium]
                       - bit_count[their_medium_tops]) * FREE_COUNT[medium_blocked]
                    + (LARGE_SOURCES[n_our_large] - LARGE_SOURCES[n_their_large]) * FREE_COUNT[large_blocked])
                 + w_pinned * pinned_term
                 + w_buried * (bit_count[our_small & their_tops] + 2 * bit_count[our_medium & their_tops]
                               - bit_count[their_small & our_tops] - 2 * bit_count[their_medium & our_tops])
                 + w_battery * (bit_count[our_large & ours_under_large]
                                + bit_count[our_medium_tops & our_small]
                                - bit_count[their_large & theirs_under_large]
                                - bit_count[their_medium_tops & their_small]) + w_tempo)
        if our_large_lines == NLIVE \
                and (our_tops != our_large or n_our_small + n_our_medium + n_our_large < 8):
            score += w_fortress
        if their_large_lines == NLIVE \
                and (their_tops != their_large or n_their_small + n_their_medium + n_their_large < 8):
            score -= w_fortress
        if ply > 88:
            plies_left = 100 - ply
            if plies_left < 3:
                score -= w_fork * fork_term
            score = score * plies_left // 12 if score >= 0 else -(-score * plies_left // 12)
        score -= penalty
        if score > EVAL_CLIP:
            score = EVAL_CLIP
        elif score < -EVAL_CLIP:
            score = -EVAL_CLIP
        if not penalty and ply <= 88:
            EVAL_CACHE[ply & 1][key] = score
        return score

    # Handle threatened internal nodes.
    def threat_node(our_small, our_medium, our_large, their_small, their_medium, their_large, depth, alpha,
                    beta, ply, key, entry, tt_move, our_tops, their_tops, their_win_cells, large_targets,
                    medium_targets, our_medium_tops, our_small_tops, their_medium_tops, their_small_tops):
        """Interior node where they threaten to win: search only the defences; extend a single defence."""
        nonlocal node_budget
        moves = list(defences(our_small, our_medium, our_large, their_small, their_medium, their_large,
                              our_tops, their_tops, their_win_cells, large_targets, medium_targets,
                              our_medium_tops, our_small_tops, their_medium_tops, their_small_tops))
        if not moves:
            return no_defence_score(our_small, our_medium, our_large, their_small, their_medium, their_large,
                                    ply)
        if tt_move >= 0 and moves[0] != tt_move and tt_move in moves:
            moves.remove(tt_move)
            moves.insert(0, tt_move)
        child_depth = depth - 1
        if use_ext and len(moves) == 1:
            child_depth = depth
        alpha_start = alpha
        best_score = -INF
        best_move = -1
        child_ply = ply + 1
        key_change = XK[ply & 1]
        pvs_node = beta - alpha > 1 and use_pvs and use_ab
        child_search = frontier_node if child_depth == 1 else alpha_beta
        cached = (EVAL_CACHE[child_ply & 1] if child_ply <= 88 else NO_CACHE).get
        move_number = 0
        for move in moves:
            move_number += 1
            child_key = key ^ key_change[move]
            if child_depth <= 0:
                score = cached(child_key)
                if score is not None:
                    node_budget -= 1
                    if not node_budget:
                        check_time()
                    score = child_ply + 1 - WIN_SCORE if score == WIN_SCORE else -score
                    if score > best_score:
                        best_score = score
                        best_move = move
                        if use_ab and score > alpha:
                            alpha = score
                            if score >= beta:
                                break
                    continue
            size = MSZ[move]
            x_mask = MX[move]
            if size == 2:
                new_small = our_small
                new_medium = our_medium
                new_large = our_large ^ x_mask
            elif size == 1:
                new_small = our_small
                new_medium = our_medium ^ x_mask
                new_large = our_large
            else:
                new_small = our_small ^ x_mask
                new_medium = our_medium
                new_large = our_large
            if child_depth > 0:
                if pvs_node and move_number > 1:
                    score = -child_search(their_small, their_medium, their_large, new_small, new_medium,
                                          new_large, child_depth, -alpha - 1, -alpha, child_ply, child_key)
                    if alpha < score < beta:
                        score = -child_search(their_small, their_medium, their_large, new_small, new_medium,
                                              new_large, child_depth, -beta, -alpha, child_ply, child_key)
                else:
                    score = -child_search(their_small, their_medium, their_large, new_small, new_medium,
                                          new_large, child_depth, -beta, -alpha, child_ply, child_key)
            else:
                score = -quiescence(their_small, their_medium, their_large, new_small, new_medium, new_large,
                                    0, -beta, -alpha, child_ply, child_key)
            if score > best_score:
                best_score = score
                best_move = move
                if use_ab and score > alpha:
                    alpha = score
                    if score >= beta:
                        break
        if use_tt and (entry is None or entry[0] <= depth):
            TT[ply][key] = (depth, -1 if best_score <= alpha_start else (1 if best_score >= beta else 0),
                            best_score, best_move)
        return best_score

    # Evaluate depth-one children directly.
    def frontier_node(our_small, our_medium, our_large, their_small, their_medium, their_large, depth, alpha,
                      beta, ply, key):
        """Search a depth-one node and evaluate its quiet children directly."""
        nonlocal node_budget, cuts, first_cuts
        node_budget -= 1
        if not node_budget:
            check_time()
        if ply >= 100:
            return draw_score
        tt_move = -1
        entry = None
        if use_tt:
            table = TT[ply]
            entry = table.get(key)
            if entry is not None:
                if use_mdp and (alpha <= NEG_BAND or beta >= MATE_BAND):
                    score = ply + 1 - WIN_SCORE
                    if alpha < score:
                        alpha = score
                    score = WIN_SCORE - ply - 2
                    if beta > score:
                        beta = score
                    if alpha >= beta:
                        return alpha
                entry_depth, entry_bound, entry_score, tt_move = entry
                if entry_depth == 1 or (entry_depth > 1 and not tt_exact):
                    if entry_bound == 0:
                        return entry_score
                    if entry_bound > 0:
                        if entry_score >= beta:
                            return entry_score
                    elif entry_score <= alpha:
                        return entry_score
        large_blocked = our_large | their_large
        medium_blocked = large_blocked | our_medium | their_medium
        large_targets = FN[large_blocked]
        medium_targets = FN[medium_blocked]
        our_medium_tops = our_medium & large_targets
        their_medium_tops = their_medium & large_targets
        our_small_tops = our_small & medium_targets
        their_small_tops = their_small & medium_targets
        our_tops = our_large | our_medium_tops | our_small_tops
        their_tops = their_large | their_medium_tops | their_small_tops
        if entry is None:
            win_cells = COMPLETE[our_tops] & large_targets
            if win_cells \
                    and can_win_now(our_small, our_medium, our_large, their_small, their_medium, their_large,
                                    win_cells, our_tops, their_tops, large_targets):
                return WIN_SCORE - ply - 1
            if use_mdp and (alpha <= NEG_BAND or beta >= MATE_BAND):
                score = ply + 1 - WIN_SCORE
                if alpha < score:
                    alpha = score
                score = WIN_SCORE - ply - 2
                if beta > score:
                    beta = score
                if alpha >= beta:
                    return alpha
        their_win_cells = COMPLETE[their_tops]
        win_cells = their_win_cells & large_targets
        if win_cells and ply < 99 \
                and can_win_now(their_small, their_medium, their_large, our_small, our_medium, our_large,
                                win_cells, their_tops, our_tops, large_targets):
            return threat_node(our_small, our_medium, our_large, their_small, their_medium, their_large, 1,
                               alpha, beta, ply, key, entry, tt_move, our_tops, their_tops, their_win_cells,
                               large_targets, medium_targets, our_medium_tops, our_small_tops,
                               their_medium_tops, their_small_tops)
        alpha_start = alpha
        best_score = -INF
        best_move = -1
        child_ply = ply + 1
        key_change = XK[ply & 1]
        killer1 = KILLER1[ply]
        killer2 = KILLER2[ply]
        can_prune = use_lmp and beta - alpha <= 1 and NEG_BAND < alpha < MATE_BAND and 100 - ply > 3
        prune_limit = LMP_LIMIT[1] if can_prune else 0
        searched = [tt_move] if tt_move >= 0 else []
        killers_tried = ()
        masks_ready = False
        quiet_count = 0
        neg_alpha = -alpha
        neg_beta = -beta
        bit_count = BC
        n_their_small = bit_count[their_small]
        n_their_medium = bit_count[their_medium]
        n_their_large = bit_count[their_large]
        near_end = child_ply > 88
        child_cache = EVAL_CACHE[child_ply & 1] if not near_end else NO_CACHE
        cached = child_cache.get
        weights_kind = -1
        # Stages: 0 TT move, 1 killers, 2 our fork cells, 3 their threats, 4 the rest by history.
        for stage in (0, 1, 2, 3, 4):
            if stage == 0:
                if tt_move < 0:
                    continue
                batch = searched
            elif stage == 1:
                if killer1 < 0 or not use_kill:
                    continue
                small_targets = FN[medium_blocked | our_small | their_small]
                batch = []
                # killer_is_legal, inline.
                for other_move in (killer1, killer2) if killer2 >= 0 else (killer1,):
                    if other_move != tt_move:
                        src = MSRC[other_move]
                        if not src & their_win_cells:
                            size = MSZ[other_move]
                            if size == 2:
                                if MDST[other_move] & large_targets \
                                        and (src & our_large if src else BC[our_large] < start_large):
                                    batch.append(other_move)
                            elif size == 1:
                                if MDST[other_move] & medium_targets \
                                        and (src & our_medium_tops if src else BC[our_medium] < start_medium):
                                    batch.append(other_move)
                            elif MDST[other_move] & small_targets \
                                    and (src & our_small_tops if src else BC[our_small] < start_small):
                                batch.append(other_move)
                if not batch:
                    continue
                searched = searched + batch
                killers_tried = batch
            else:
                if not masks_ready:
                    masks_ready = True
                    small_targets = FN[medium_blocked | our_small | their_small]
                    no_medium = NOT[our_medium | their_medium]
                    our_on_theirs = (our_large & (their_medium | (their_small & no_medium))) \
                        | (our_medium_tops & their_small)
                    pinned = their_win_cells & our_on_theirs
                    not_our_tops = NOT[our_tops]
                    our_twos = L2[our_tops] & NOTOUCH[their_large]
                    their_twos = L2[their_tops] & NOTOUCH[our_large]
                    fork_cells = LS2[our_twos] & not_our_tops
                    threat_cells = ((LS2[their_twos] & NOT[their_tops])
                                    | (LS1[their_twos | L3[their_tops]] & their_tops)) & NOT[fork_cells]
                    other_cells = NOT[fork_cells | threat_cells]
                    tactical_cells = (LS1[our_twos] & not_our_tops) | threat_cells | their_tops
                if stage == 2:
                    stage_cells = fork_cells
                elif stage == 3:
                    stage_cells = threat_cells
                else:
                    stage_cells = other_cells
                if not stage_cells:
                    continue
                batch = moves_to_cells(stage_cells, BC[our_large] < start_large,
                                       BC[our_medium] < start_medium, BC[our_small] < start_small, our_large,
                                       our_medium_tops, our_small_tops, large_targets, medium_targets,
                                       small_targets, our_on_theirs, pinned, their_tops, HISTORY_KEY[ply & 1])
                for other_move in searched:
                    if other_move in batch:
                        batch.remove(other_move)
                if not batch:
                    continue
            for move in batch:
                if can_prune and stage == 4 and not MDST[move] & tactical_cells:
                    quiet_count += 1
                    if quiet_count > prune_limit and best_score > NEG_BAND:
                        continue
                node_budget -= 1
                if not node_budget:
                    check_time()
                child_key = key ^ key_change[move]
                score = cached(child_key)
                if score is None:
                    size = MSZ[move]
                    if size == 2:
                        new_small = our_small
                        new_medium = our_medium
                        new_large = our_large ^ MX[move]
                        new_large_blocked = new_large | their_large
                        new_medium_blocked = new_large_blocked | our_medium | their_medium
                        new_large_targets = FN[new_large_blocked]
                        new_medium_targets = FN[new_medium_blocked]
                        their_new_medium_tops = their_medium & new_large_targets
                        new_medium_tops = our_medium & new_large_targets
                        their_new_small_tops = their_small & new_medium_targets
                        new_small_tops = our_small & new_medium_targets
                        their_new_tops = their_large | their_new_medium_tops | their_new_small_tops
                        new_tops = new_large | new_medium_tops | new_small_tops
                        their_new_win_cells = COMPLETE[their_new_tops]
                    elif size == 1:
                        x_mask = MX[move]
                        new_small = our_small
                        new_medium = our_medium ^ x_mask
                        new_large = our_large
                        new_large_targets = large_targets
                        new_medium_blocked = large_blocked | new_medium | their_medium
                        new_medium_targets = FN[new_medium_blocked]
                        their_new_medium_tops = their_medium_tops
                        new_medium_tops = our_medium_tops ^ x_mask
                        their_new_small_tops = their_small & new_medium_targets
                        new_small_tops = our_small & new_medium_targets
                        their_new_tops = their_large | their_new_medium_tops | their_new_small_tops
                        new_tops = our_large | new_medium_tops | new_small_tops
                        their_new_win_cells = COMPLETE[their_new_tops]
                    else:
                        x_mask = MX[move]
                        new_small = our_small ^ x_mask
                        new_medium = our_medium
                        new_large = our_large
                        new_large_targets = large_targets
                        new_medium_blocked = medium_blocked
                        new_medium_targets = medium_targets
                        their_new_medium_tops = their_medium_tops
                        new_medium_tops = our_medium_tops
                        their_new_small_tops = their_small_tops
                        new_small_tops = our_small_tops ^ x_mask
                        their_new_tops = their_tops
                        new_tops = our_tops ^ x_mask
                        their_new_win_cells = their_win_cells
                    if near_end:
                        node_budget += 1
                        score = quiescence(their_small, their_medium, their_large, new_small, new_medium,
                                           new_large, 0, neg_beta, neg_alpha, child_ply, child_key)
                    else:
                        new_win_cells = COMPLETE[new_tops]
                        if their_new_win_cells or new_win_cells:
                            win_cells = their_new_win_cells & new_large_targets
                            if win_cells \
                                    and (n_their_large < start_large
                                         or can_win_now(their_small, their_medium, their_large, new_small,
                                                        new_medium, new_large, win_cells, their_new_tops,
                                                        new_tops, new_large_targets)):
                                child_cache[child_key] = WIN_SCORE
                                score = WIN_SCORE - child_ply - 1
                            else:
                                win_cells = new_win_cells & new_large_targets
                                if win_cells \
                                        and can_win_now(new_small, new_medium, new_large, their_small,
                                                        their_medium, their_large, win_cells, new_tops,
                                                        their_new_tops, new_large_targets):
                                    if quiescence_limit < 0 and child_ply - root_ply < quiescence_guard:
                                        score = quiescence_defences(their_small, their_medium, their_large,
                                                                    new_small, new_medium, new_large, 0,
                                                                    neg_beta, neg_alpha, child_ply, child_key,
                                                                    their_new_tops, new_tops, new_win_cells,
                                                                    new_large_targets, new_medium_targets,
                                                                    their_new_medium_tops,
                                                                    their_new_small_tops, new_medium_tops,
                                                                    new_small_tops)
                                    else:
                                        node_budget += 1
                                        score = quiescence(their_small, their_medium, their_large, new_small,
                                                           new_medium, new_large, 0, neg_beta, neg_alpha,
                                                           child_ply, child_key)
                        if score is None:
                            move_kind = MKIND[move]
                            # Terms that depend only on piece counts: shared by all board moves.
                            if move_kind != weights_kind:
                                if weights_kind < 0:
                                    their_large_lines = TC[their_large]
                                    their_large_value = VL[their_large]
                                    their_fortress = their_large_lines == NLIVE \
                                        and n_their_large + n_their_medium + n_their_small
                                weights_kind = move_kind
                                n_new_small = bit_count[our_small]
                                n_new_medium = bit_count[our_medium]
                                n_new_large = bit_count[our_large]
                                if move_kind:
                                    if move_kind == 3:
                                        n_new_large += 1
                                    elif move_kind == 2:
                                        n_new_medium += 1
                                    else:
                                        n_new_small += 1
                                (w_open_two, w_fork, w_dead_three, w_large_line, w_fortress, w_key_cell,
                                 w_reserve_large, w_reserve_other, w_free_large, w_mobility, w_pinned,
                                 w_buried, w_battery,
                                 w_tempo) = WEIGHT_ROWS[16 - n_new_small - n_new_medium - n_new_large
                                                        - n_their_small - n_their_medium - n_their_large]
                                count_terms = w_reserve_large * (n_new_large - n_their_large) \
                                    + w_reserve_other * (n_new_small + n_new_medium - n_their_small
                                                         - n_their_medium) + w_tempo
                                small_hand_diff = SMALL_IN_HAND[n_their_small] - SMALL_IN_HAND[n_new_small]
                                medium_hand_diff = MEDIUM_IN_HAND[n_their_medium] \
                                    - MEDIUM_IN_HAND[n_new_medium]
                                large_source_term = (LARGE_SOURCES[n_their_large]
                                                     - LARGE_SOURCES[n_new_large]) * w_mobility
                            no_medium_after = NOT[their_medium | new_medium]
                            theirs_under_large = their_medium | (their_small & no_medium_after)
                            ours_under_large = new_medium | (new_small & no_medium_after)
                            their_large_on_ours = their_large & ours_under_large
                            our_large_on_theirs = new_large & theirs_under_large
                            their_free_large = their_large ^ their_large_on_ours
                            our_free_large = new_large ^ our_large_on_theirs
                            blocks_theirs = new_large
                            blocks_ours = their_large
                            dead_threes = 0
                            pinned_term = 0
                            if new_win_cells:
                                pins = new_win_cells \
                                    & (their_large_on_ours | (their_new_medium_tops & new_small))
                                dead_threes = -THREE_COUNT[new_tops]
                                if pins:
                                    dead_threes -= bit_count[pins]
                                    pinned_term = bit_count[pins & their_new_medium_tops] \
                                        + 2 * bit_count[pins & their_large]
                                    if n_their_large >= start_large \
                                            and not their_large ^ (their_large & pins):
                                        blocks_theirs |= new_medium_tops
                                        if n_their_medium >= start_medium \
                                                and not their_new_medium_tops \
                                                ^ (their_new_medium_tops & pins):
                                            blocks_theirs |= new_small_tops
                                their_free_large &= NOT[new_win_cells]
                            if their_new_win_cells:
                                pins = their_new_win_cells \
                                    & (our_large_on_theirs | (new_medium_tops & their_small))
                                dead_threes += THREE_COUNT[their_new_tops]
                                if pins:
                                    dead_threes += bit_count[pins]
                                    pinned_term -= bit_count[pins & new_medium_tops] \
                                        + 2 * bit_count[pins & new_large]
                                    if n_new_large >= start_large and not new_large ^ (new_large & pins):
                                        blocks_ours |= their_new_medium_tops
                                        if n_new_medium >= start_medium \
                                                and not new_medium_tops ^ (new_medium_tops & pins):
                                            blocks_ours |= their_new_small_tops
                                our_free_large &= NOT[their_new_win_cells]
                            their_new_twos = L2[their_new_tops] & NOTOUCH[blocks_theirs]
                            new_twos = L2[new_tops] & NOTOUCH[blocks_ours]
                            fork_term = 0
                            forks = LS2[their_new_twos]
                            if forks:
                                forks &= NOT[their_new_tops]
                                if forks and (n_their_large < start_large or their_free_large):
                                    fork_term = 2 * bit_count[forks]
                            forks = LS2[new_twos]
                            if forks:
                                forks &= NOT[new_tops]
                                if forks and (n_new_large < start_large or our_free_large):
                                    fork_term -= bit_count[forks]
                            our_large_lines = TC[new_large]
                            score = (w_open_two * (bit_count[their_new_twos] - bit_count[new_twos])
                                     + w_fork * fork_term + w_dead_three * dead_threes
                                     + w_large_line * (their_large_lines - our_large_lines)
                                     + w_key_cell * (VS[their_new_small_tops] + VM[their_new_medium_tops]
                                                     + their_large_value - VS[new_small_tops]
                                                     - VM[new_medium_tops] - VL[new_large]) + count_terms
                                     + w_free_large * (bit_count[their_free_large]
                                                       - bit_count[our_free_large])
                                     + w_mobility
                                     * ((small_hand_diff + bit_count[their_new_small_tops]
                                         - bit_count[new_small_tops])
                                        * FREE_COUNT[new_medium_blocked | their_small | new_small]
                                        + (medium_hand_diff + bit_count[their_new_medium_tops]
                                           - bit_count[new_medium_tops]) * bit_count[new_medium_targets])
                                     + w_pinned * pinned_term
                                     + w_buried * (bit_count[their_small & new_tops]
                                                   + 2 * bit_count[their_medium & new_tops]
                                                   - bit_count[new_small & their_new_tops]
                                                   - 2 * bit_count[new_medium & their_new_tops])
                                     + w_battery * (bit_count[their_large & theirs_under_large]
                                                    + bit_count[their_new_medium_tops & their_small]
                                                    - bit_count[new_large & ours_under_large]
                                                    - bit_count[new_medium_tops & new_small]))
                            if large_source_term:
                                score += large_source_term * bit_count[new_large_targets]
                            if their_fortress and (their_new_tops != their_large or their_fortress < 8):
                                score += w_fortress
                            if our_large_lines == NLIVE \
                                    and (new_tops != new_large
                                         or n_new_small + n_new_medium + n_new_large < 8):
                                score -= w_fortress
                            if score > EVAL_CLIP:
                                score = EVAL_CLIP
                            elif score < NEG_CLIP:
                                score = NEG_CLIP
                            child_cache[child_key] = score
                elif score == WIN_SCORE:
                    score = WIN_SCORE - child_ply - 1
                score = -score
                if score > best_score:
                    if score >= beta and use_ab:
                        cuts += 1
                        if best_score == -INF:
                            first_cuts += 1
                        best_score = score
                        best_move = move
                        break
                    best_score = score
                    best_move = move
                    if score > alpha and use_ab:
                        alpha = score
                        neg_alpha = -score
            else:
                continue
            move = best_move
            if use_kill and killer1 != move:
                KILLER2[ply] = killer1
                KILLER1[ply] = move
            if use_hist:
                if stage == 4:
                    tried = list(killers_tried) + batch[:batch.index(move)]
                    if tried:
                        update_history(HISTORY[ply & 1], move, 1, tried)
                elif stage == 1:
                    tried = batch[:batch.index(move)]
                    if tried:
                        update_history(HISTORY[ply & 1], move, 1, tried)
            break
        if best_move < 0:
            return -(WIN_SCORE - ply - 1)
        if use_tt and (entry is None or entry[0] <= 1):
            table[key] = (1, -1 if best_score <= alpha_start else (1 if best_score >= beta else 0),
                          best_score, best_move)
        return best_score

    # Search reference: https://github.com/AndyGrant/Ethereal/blob/master/src/search.c
    def alpha_beta(our_small, our_medium, our_large, their_small, their_medium, their_large, depth, alpha,
                   beta, ply, key):
        """Search with alpha-beta, move ordering, and enabled reductions."""
        nonlocal node_budget, cuts, first_cuts
        node_budget -= 1
        if not node_budget:
            check_time()
        if ply >= 100:
            return draw_score
        tt_move = -1
        entry = None
        if use_tt:
            table = TT[ply]
            entry = table.get(key)
            if entry is not None:
                if use_mdp and (alpha <= NEG_BAND or beta >= MATE_BAND):
                    score = ply + 1 - WIN_SCORE
                    if alpha < score:
                        alpha = score
                    score = WIN_SCORE - ply - 2
                    if beta > score:
                        beta = score
                    if alpha >= beta:
                        return alpha
                entry_depth, entry_bound, entry_score, tt_move = entry
                if entry_depth == depth or (entry_depth > depth and not tt_exact):
                    if entry_bound == 0:
                        return entry_score
                    if entry_bound > 0:
                        if entry_score >= beta:
                            return entry_score
                    elif entry_score <= alpha:
                        return entry_score
        large_blocked = our_large | their_large
        medium_blocked = large_blocked | our_medium | their_medium
        large_targets = FN[large_blocked]
        medium_targets = FN[medium_blocked]
        our_medium_tops = our_medium & large_targets
        their_medium_tops = their_medium & large_targets
        our_small_tops = our_small & medium_targets
        their_small_tops = their_small & medium_targets
        our_tops = our_large | our_medium_tops | our_small_tops
        their_tops = their_large | their_medium_tops | their_small_tops
        if entry is None:
            win_cells = COMPLETE[our_tops] & large_targets
            if win_cells \
                    and can_win_now(our_small, our_medium, our_large, their_small, their_medium, their_large,
                                    win_cells, our_tops, their_tops, large_targets):
                return WIN_SCORE - ply - 1
            if use_mdp and (alpha <= NEG_BAND or beta >= MATE_BAND):
                score = ply + 1 - WIN_SCORE
                if alpha < score:
                    alpha = score
                score = WIN_SCORE - ply - 2
                if beta > score:
                    beta = score
                if alpha >= beta:
                    return alpha
        their_win_cells = COMPLETE[their_tops]
        win_cells = their_win_cells & large_targets
        if win_cells and ply < 99 \
                and can_win_now(their_small, their_medium, their_large, our_small, our_medium, our_large,
                                win_cells, their_tops, our_tops, large_targets):
            return threat_node(our_small, our_medium, our_large, their_small, their_medium, their_large,
                               depth, alpha, beta, ply, key, entry, tt_move, our_tops, their_tops,
                               their_win_cells, large_targets, medium_targets, our_medium_tops,
                               our_small_tops, their_medium_tops, their_small_tops)
        alpha_start = alpha
        best_score = -INF
        best_move = -1
        child_ply = ply + 1
        child_depth = depth - 1
        key_change = XK[ply & 1]
        killer1 = KILLER1[ply]
        killer2 = KILLER2[ply]
        is_pv = beta - alpha > 1
        pvs_node = is_pv and use_pvs and use_ab
        can_reduce = use_lmr and depth >= 3 and not is_pv and 100 - ply > depth
        can_prune = use_lmp and depth <= 3 and not is_pv and NEG_BAND < alpha < MATE_BAND \
            and 100 - ply > depth + 2
        prune_limit = LMP_LIMIT[depth] if can_prune else 0
        searched = [tt_move] if tt_move >= 0 else []
        killers_tried = ()
        masks_ready = False
        quiet_count = 0
        move_number = 0
        child_search = frontier_node if child_depth == 1 else alpha_beta
        # Stages: 0 TT move, 1 killers, 2 our fork cells, 3 their threats, 4 the rest by history.
        for stage in (0, 1, 2, 3, 4):
            if stage == 0:
                if tt_move < 0:
                    continue
                batch = searched
            elif stage == 1:
                if killer1 < 0 or not use_kill:
                    continue
                small_targets = FN[medium_blocked | our_small | their_small]
                batch = []
                if killer1 != tt_move \
                        and killer_is_legal(killer1, our_small, our_medium, our_large, our_medium_tops,
                                            our_small_tops, large_targets, medium_targets, small_targets,
                                            their_win_cells):
                    batch.append(killer1)
                if killer2 >= 0 and killer2 != tt_move \
                        and killer_is_legal(killer2, our_small, our_medium, our_large, our_medium_tops,
                                            our_small_tops, large_targets, medium_targets, small_targets,
                                            their_win_cells):
                    batch.append(killer2)
                if not batch:
                    continue
                searched = searched + batch
                killers_tried = batch
            else:
                if not masks_ready:
                    masks_ready = True
                    small_targets = FN[medium_blocked | our_small | their_small]
                    no_medium = NOT[our_medium | their_medium]
                    our_on_theirs = (our_large & (their_medium | (their_small & no_medium))) \
                        | (our_medium_tops & their_small)
                    pinned = their_win_cells & our_on_theirs
                    not_our_tops = NOT[our_tops]
                    our_twos = L2[our_tops] & NOTOUCH[their_large]
                    their_twos = L2[their_tops] & NOTOUCH[our_large]
                    fork_cells = LS2[our_twos] & not_our_tops
                    threat_cells = ((LS2[their_twos] & NOT[their_tops])
                                    | (LS1[their_twos | L3[their_tops]] & their_tops)) & NOT[fork_cells]
                    other_cells = NOT[fork_cells | threat_cells]
                    tactical_cells = (LS1[our_twos] & not_our_tops) | threat_cells | their_tops
                if stage == 2:
                    stage_cells = fork_cells
                elif stage == 3:
                    stage_cells = threat_cells
                else:
                    stage_cells = other_cells
                if not stage_cells:
                    continue
                batch = moves_to_cells(stage_cells, BC[our_large] < start_large,
                                       BC[our_medium] < start_medium, BC[our_small] < start_small, our_large,
                                       our_medium_tops, our_small_tops, large_targets, medium_targets,
                                       small_targets, our_on_theirs, pinned, their_tops, HISTORY_KEY[ply & 1])
                for other_move in searched:
                    if other_move in batch:
                        batch.remove(other_move)
                if not batch:
                    continue
            for move in batch:
                move_number += 1
                if can_prune and stage == 4 and not MDST[move] & tactical_cells:
                    quiet_count += 1
                    if quiet_count > prune_limit and best_score > NEG_BAND:
                        continue
                size = MSZ[move]
                x_mask = MX[move]
                if size == 2:
                    new_small = our_small
                    new_medium = our_medium
                    new_large = our_large ^ x_mask
                elif size == 1:
                    new_small = our_small
                    new_medium = our_medium ^ x_mask
                    new_large = our_large
                else:
                    new_small = our_small ^ x_mask
                    new_medium = our_medium
                    new_large = our_large
                child_key = key ^ key_change[move]
                if pvs_node and move_number > 1:
                    score = -child_search(their_small, their_medium, their_large, new_small, new_medium,
                                          new_large, child_depth, -alpha - 1, -alpha, child_ply, child_key)
                    if alpha < score < beta:
                        score = -child_search(their_small, their_medium, their_large, new_small, new_medium,
                                              new_large, child_depth, -beta, -alpha, child_ply, child_key)
                else:
                    reduction = 0
                    if can_reduce and move_number > 5 and stage == 4 and not MDST[move] & tactical_cells:
                        src = MSRC[move]
                        if not (src
                                and src
                                & ((our_large & (our_medium | (our_small & no_medium)))
                                   | (our_medium_tops & our_small))):
                            reduction = LMR[depth][move_number]
                            if reduction > depth - 2:
                                reduction = depth - 2
                    if reduction > 0:
                        reduced_depth = child_depth - reduction
                        score = -(frontier_node if reduced_depth == 1
                                  else alpha_beta)(their_small, their_medium, their_large, new_small,
                                                   new_medium, new_large, reduced_depth, -beta, -alpha,
                                                   child_ply, child_key)
                        if score > alpha:
                            score = -child_search(their_small, their_medium, their_large, new_small,
                                                  new_medium, new_large, child_depth, -beta, -alpha,
                                                  child_ply, child_key)
                    else:
                        score = -child_search(their_small, their_medium, their_large, new_small, new_medium,
                                              new_large, child_depth, -beta, -alpha, child_ply, child_key)
                if score > best_score:
                    best_score = score
                    best_move = move
                    if use_ab and score > alpha:
                        alpha = score
                        if score >= beta:
                            cuts += 1
                            if move_number == 1:
                                first_cuts += 1
                            break
            else:
                continue
            move = best_move
            if stage == 1 or stage == 4 \
                    or (stage == 0 and not MDST[move] & their_tops and not COMPLETE[our_tops | MDST[move]]):
                if use_kill and killer1 != move:
                    KILLER2[ply] = killer1
                    KILLER1[ply] = move
                if use_hist:
                    if stage == 4:
                        tried = list(killers_tried) + batch[:batch.index(move)]
                    elif stage == 1:
                        tried = batch[:batch.index(move)]
                    else:
                        tried = ()
                    if tried or depth > 3:
                        update_history(HISTORY[ply & 1], move, depth, tried)
            break
        if best_move < 0:
            return -(WIN_SCORE - ply - 1)
        if use_tt and (entry is None or entry[0] <= depth):
            table[key] = (depth, -1 if best_score <= alpha_start else (1 if best_score >= beta else 0),
                          best_score, best_move)
        return best_score

    def position_key(our_small, our_medium, our_large, their_small, their_medium, their_large, ply):
        """96-bit key of the position, player 1's planes first."""
        if ply & 1:
            our_small, our_medium, our_large, their_small, their_medium, their_large = their_small, \
                their_medium, their_large, our_small, our_medium, our_large
        return our_small | our_medium << 16 | our_large << 32 | their_small << 48 | their_medium << 64 \
            | their_large << 80

    def apply_move(move, our_small, our_medium, our_large):
        """Our three planes after the move."""
        size = MSZ[move]
        x_mask = MX[move]
        if size == 2:
            return our_small, our_medium, our_large ^ x_mask
        if size == 1:
            return our_small, our_medium ^ x_mask, our_large
        return our_small ^ x_mask, our_medium, our_large

    def tops(our_small, our_medium, our_large, their_small, their_medium, their_large):
        """Visible pieces of both sides: (our_tops, their_tops)."""
        large_blocked = our_large | their_large
        medium_blocked = large_blocked | our_medium | their_medium
        large_targets = FN[large_blocked]
        medium_targets = FN[medium_blocked]
        return our_large | (our_medium & large_targets) | (our_small & medium_targets), their_large \
            | (their_medium & large_targets) | (their_small & medium_targets)

    def classify_root_moves(our_small, our_medium, our_large, their_small, their_medium, their_large, ply):
        """Return a winning move, safe moves, and non-revealing moves."""
        safe = []
        unrevealed = []
        for move in legal_moves(our_small, our_medium, our_large, their_small, their_medium, their_large):
            new_small, new_medium, new_large = apply_move(move, our_small, our_medium, our_large)
            new_tops, their_new_tops = tops(new_small, new_medium, new_large, their_small, their_medium,
                                            their_large)
            if WIN[their_new_tops]:
                continue
            if WIN[new_tops]:
                return move, safe, unrevealed
            unrevealed.append(move)
            new_large_targets = FN[new_large | their_large]
            their_new_win_cells = COMPLETE[their_new_tops] & new_large_targets
            if not (their_new_win_cells and ply < 99
                    and can_win_now(their_small, their_medium, their_large, new_small, new_medium, new_large,
                                    their_new_win_cells, their_new_tops, new_tops, new_large_targets)):
                safe.append(move)
        return -1, safe, unrevealed

    def count_winning_moves(our_small, our_medium, our_large, their_small, their_medium, their_large):
        """How many of our moves win at once (used only in lost positions)."""
        count = 0
        for move in legal_moves(our_small, our_medium, our_large, their_small, their_medium, their_large):
            new_small, new_medium, new_large = apply_move(move, our_small, our_medium, our_large)
            new_tops, their_new_tops = tops(new_small, new_medium, new_large, their_small, their_medium,
                                            their_large)
            if WIN[new_tops] and not WIN[their_new_tops]:
                count += 1
        return count

    def search_root(our_small, our_medium, our_large, their_small, their_medium, their_large, ply, start_time,
                    time_stop, time_new_iter, node_limit, max_depth, draw_value, fault_nodes,
                    fault_type=RuntimeError):
        """Run root tactics and iterative deepening."""
        nonlocal node_budget, nodes_done, deadline, node_cap, root_ply, draw_score, fault_at, fault_error, \
            cuts, first_cuts, lowest_ply
        node_budget = 64
        nodes_done = 0
        deadline = start_time + time_stop
        node_cap = node_limit if node_limit > 0 else 1 << 60
        root_ply = ply
        draw_score = draw_value
        fault_at = fault_nodes
        fault_error = fault_type
        cuts = 0
        first_cuts = 0
        # Tables of plies already passed are never probed again.
        for index in range(lowest_ply, min(ply, 102)):
            if TT[index]:
                TT[index] = {}
        lowest_ply = max(lowest_ply, ply)
        # Keep the tables well under the cap, far plies first.
        if sum(map(len, TT)) > tt_cap * 2 // 3:
            for index in range(min(ply + 8, 102), 102):
                if TT[index]:
                    TT[index] = {}
            if sum(map(len, TT)) > tt_cap * 2 // 3:
                for index in range(102):
                    if TT[index]:
                        TT[index] = {}
        if len(EVAL_CACHE[0]) + len(EVAL_CACHE[1]) > _EVAL_CACHE_CAP * 2 // 3:
            EVAL_CACHE[0].clear()
            EVAL_CACHE[1].clear()
        for history_row in HISTORY:
            for move in range(816):
                history_row[move] = (history_row[move] + PRIOR[move]) >> 1

        info = {"ply": ply, "depth": 0, "nodes": 0, "score": 0.0, "raw": 0, "elapsed": 0.0, "kind": "search",
                "cuts": 0, "first_cuts": 0, "tt": 0, "partial": False}

        def finish(code, kind, depth, score):
            """Record the chosen move (repetition count, info) and return (code, info)."""
            new_key = root_key ^ key_change[code]
            played_positions[new_key] = played_positions.get(new_key, 0) + 1
            info["kind"] = kind
            info["depth"] = depth
            info["raw"] = score
            info["score"] = score / _UNIT
            info["nodes"] = nodes_done + 64 - node_budget
            info["elapsed"] = _clock() - start_time
            info["cuts"] = cuts
            info["first_cuts"] = first_cuts
            info["tt"] = sum(map(len, TT))
            return code, info

        key_change = XK[ply & 1]
        root_key = position_key(our_small, our_medium, our_large, their_small, their_medium, their_large, ply)
        win_move, safe, unrevealed = classify_root_moves(our_small, our_medium, our_large, their_small,
                                                         their_medium, their_large, ply)
        if win_move >= 0:
            return finish(win_move, "win", 0, WIN_SCORE - ply - 1)
        if not safe:
            candidates = unrevealed \
                or legal_moves(our_small, our_medium, our_large, their_small, their_medium, their_large)
            best_move = candidates[0]
            # Every move loses: leave them as few winning replies as possible.
            if unrevealed and len(candidates) > 1:
                fewest = 1 << 30
                for move in candidates:
                    new_small, new_medium, new_large = apply_move(move, our_small, our_medium, our_large)
                    count = count_winning_moves(their_small, their_medium, their_large, new_small, new_medium,
                                                new_large)
                    if count < fewest:
                        fewest = count
                        best_move = move
            return finish(best_move, "lost", 0, -(WIN_SCORE - ply - 2 if unrevealed else WIN_SCORE - ply - 1))
        if len(safe) == 1:
            return finish(safe[0], "forced", 0, 0)

        moves = safe
        best_move = moves[0]
        best_score = 0
        done_depth = 0
        depth = 1
        depth_limit = min(max_depth, 100 - ply)
        child_ply = ply + 1
        partial = False
        iter_move = -1
        iter_score = -INF
        try:
            while depth <= depth_limit:
                if _clock() - start_time >= time_new_iter or nodes_done + 64 - node_budget >= node_cap:
                    break
                alpha = -INF
                iter_move = -1
                iter_score = -INF
                scores = {}
                child_depth = depth - 1
                for index, move in enumerate(moves):
                    new_small, new_medium, new_large = apply_move(move, our_small, our_medium, our_large)
                    child_key = root_key ^ key_change[move]
                    # A position we already made counts for less, more each time.
                    penalty = min(played_positions.get(child_key, 0), 4) * repeat_penalty
                    # Penalties apply to heuristic scores only, never to a proven bound.
                    alpha_rep = alpha + penalty if -MATE_BAND < alpha < MATE_BAND else alpha
                    if child_depth > 0:
                        child_search = frontier_node if child_depth == 1 else alpha_beta
                        if index == 0 or not use_pvs or not use_ab:
                            score = -child_search(their_small, their_medium, their_large, new_small,
                                                  new_medium, new_large, child_depth, -INF, -alpha_rep,
                                                  child_ply, child_key)
                        else:
                            score = -child_search(their_small, their_medium, their_large, new_small,
                                                  new_medium, new_large, child_depth, -alpha_rep - 1,
                                                  -alpha_rep, child_ply, child_key)
                            if score > alpha_rep:
                                score = -child_search(their_small, their_medium, their_large, new_small,
                                                      new_medium, new_large, child_depth, -INF, -alpha_rep,
                                                      child_ply, child_key)
                    else:
                        score = -quiescence(their_small, their_medium, their_large, new_small, new_medium,
                                            new_large, 0, -INF, -alpha_rep, child_ply, child_key)
                    if penalty and -MATE_BAND < score < MATE_BAND:
                        score -= penalty
                    scores[move] = score
                    if score > iter_score:
                        iter_score = score
                        iter_move = move
                        if use_ab and score > alpha:
                            alpha = score
                moves = sorted(moves, key=scores.__getitem__, reverse=True)
                if moves[0] != iter_move:
                    moves.remove(iter_move)
                    moves.insert(0, iter_move)
                best_move = iter_move
                best_score = iter_score
                done_depth = depth
                iter_move = -1
                if abs(best_score) > MATE_BAND and depth >= WIN_SCORE - abs(best_score) - ply:
                    break
                depth += 1
        except SearchTimeout:
            if iter_move >= 0 and iter_move != best_move:
                partial = True
                best_move = iter_move
                best_score = iter_score
            elif iter_move >= 0:
                best_score = iter_score
        except MemoryError:
            clear_tables()
            info["error"] = "MemoryError"
            if iter_move >= 0:
                best_move = iter_move
                best_score = iter_score
        except Exception as error:
            info["error"] = repr(error)
            if iter_move >= 0:
                best_move = iter_move
                best_score = iter_score
        info["partial"] = partial
        return finish(best_move, "search", done_depth, best_score)

    def clear_tables():
        """Clear every search table (after a memory error)."""
        for table in TT:
            table.clear()
        EVAL_CACHE[0].clear()
        EVAL_CACHE[1].clear()

    return {"search_root": search_root, "quiescence": quiescence, "alpha_beta": alpha_beta,
            "can_win_now": can_win_now, "defences": defences, "moves_to_cells": moves_to_cells,
            "legal_moves": legal_moves, "classify_root_moves": classify_root_moves,
            "no_defence_score": no_defence_score, "tops": tops, "position_key": position_key,
            "apply_move": apply_move, "clear_tables": clear_tables, "killer_is_legal": killer_is_legal,
            "frontier_node": frontier_node, "threat_node": threat_node,
            "quiescence_defences": quiescence_defences, "EVAL_CACHE": EVAL_CACHE, "TT": TT,
            "HISTORY": HISTORY, "KILLER1": KILLER1, "KILLER2": KILLER2, "WEIGHT_ROWS": WEIGHT_ROWS}


@register_agent("student_agent")
class StudentAgent(Agent):
    """The referee interface: reads the board, runs the engine, falls back to a legal move on failure."""

    def __init__(self):
        """Switches, test hooks and state. The board tables are built once here."""
        super().__init__()
        self.name = "StudentAgent"
        # Time budget and test hooks (this version's values).
        self.time_stop = 1.50           # stop the search this many seconds after the call
        self.time_new_iter = 1.48       # start a new depth only before this
        self.node_limit = 0             # > 0: stop after about this many nodes (tests)
        self.max_depth = 100            # depth limit
        self.use_tt = True              # transposition table
        self.use_lmr = True             # late move reductions
        self.use_pvs = True             # principal variation search
        self.use_mdp = True             # mate distance pruning
        self.use_qs = True              # quiescence: search defences at the horizon
        self.use_ext = True             # extend a threatened node with a single defence
        self.use_lmp = False            # late move pruning
        self.use_ab = True              # False: plain minimax with the same node rules
        self.use_hist = True            # history move ordering
        self.use_kill = True            # killer moves
        self.tt_exact = False           # True: use a TT entry only at exactly the same depth
        self.q_plies = _QUIESCENCE_PLIES  # extra plies of defences at the horizon
        self.q_guard = _QUIESCENCE_PLY_GUARD  # no defence search this many plies past the root
        self.tt_cap = _TT_CAP           # TT entries before the tables are trimmed
        self.contempt = _CONTEMPT       # draw score at the ply cap, points
        self.threat_penalty = _THREAT_PENALTY  # unanswered threat at the horizon, points
        self.rep_penalty = _REP_PENALTY  # per earlier visit of a root position, points
        self.lmp_limits = (0, 6, 12, 22)  # quiet moves kept, by remaining depth
        self.weights = _WEIGHTS         # evaluation weights (every configuration)
        self.ply_override = None        # int: ply of the next call (tests)
        self.fault_raise_at = 0         # > 0: raise fault_exception after this many nodes (tests)
        self.fault_exception = RuntimeError
        self.fault_corrupt = False      # True: return an illegal move (tests)
        self.last_info = {}             # diagnostics of the last search

        self._turns = 0                 # steps taken this game
        self._placed = 0                # pieces on the board at the last step
        self._tables = _Tables()        # board tables, built once
        self._live = {}                 # free mask -> _LiveTables
        self._engine = None             # engine for the current setup
        self._engine_key = None         # setup and switches of _engine
        # Collect, then freeze, so that a collection between steps has little to walk.
        gc.unfreeze()
        gc.collect()
        gc.freeze()

    def _get_engine(self, free, start_counts, player):
        """The engine for this obstacle, piece set, seat and switches; rebuilt only when one changes."""
        engine_key = (free, start_counts, player, self.use_tt, self.use_lmr, self.use_pvs, self.use_mdp,
                      self.use_qs, self.use_ext, self.use_lmp, self.use_ab, self.use_hist, self.use_kill,
                      self.tt_exact, self.q_plies, self.q_guard, self.tt_cap, self.threat_penalty,
                      self.rep_penalty, tuple(self.lmp_limits), tuple(self.weights))
        if engine_key != self._engine_key:
            live = self._live.get(free)
            if live is None:
                live = _LiveTables(self._tables, free)
                self._live = {free: live}
            config = {"use_tt": self.use_tt, "use_lmr": self.use_lmr, "use_pvs": self.use_pvs,
                      "use_mdp": self.use_mdp, "use_qs": self.use_qs, "use_ext": self.use_ext,
                      "use_lmp": self.use_lmp, "use_ab": self.use_ab, "use_hist": self.use_hist,
                      "use_kill": self.use_kill, "tt_exact": self.tt_exact, "q_plies": self.q_plies,
                      "q_guard": self.q_guard, "tt_cap": self.tt_cap, "threat_penalty": self.threat_penalty,
                      "rep_penalty": self.rep_penalty, "lmp_limits": tuple(self.lmp_limits),
                      "weights": tuple(self.weights)}
            self._engine = _make_engine(self._tables, live, start_counts, config)
            self._engine_key = engine_key
        return self._engine

    def _choose_move(self, board, reserves, player, start_time):
        """Encode the board, run the engine, and decode its move."""
        cells = board.tolist()
        reserve_rows = reserves.tolist()
        planes = [0, 0, 0, 0, 0, 0, 0]
        cell_index = 0
        for row in cells:
            for cell in row:
                bit = 1 << cell_index
                cell_index += 1
                small_owner, medium_owner, large_owner = cell
                if small_owner == 3:
                    planes[6] = bit
                    continue
                if small_owner:
                    planes[small_owner * 3 - 3] |= bit
                if medium_owner:
                    planes[medium_owner * 3 - 2] |= bit
                if large_owner:
                    planes[large_owner * 3 - 1] |= bit
        free = 65535 ^ planes[6]
        bit_count = self._tables.BC
        start_counts = (reserve_rows[1][0] + bit_count[planes[0]], reserve_rows[1][1] + bit_count[planes[1]],
                        reserve_rows[1][2] + bit_count[planes[2]])
        placed = 16 - sum(reserve_rows[1]) - sum(reserve_rows[2])
        # Pieces never return to the hand: fewer pieces on the board means a new game.
        if placed < self._placed:
            self._turns = 1
            self._engine_key = None
        self._placed = placed
        # The ply comes from the step count; only an impossible value is corrected.
        ply = 2 * (self._turns - 1) + player - 1
        if self.ply_override is not None:
            ply = self.ply_override
        elif ply < placed:
            ply = placed + ((placed ^ (player - 1)) & 1)
        if ply > 99:
            ply = 99
        engine = self._get_engine(free, start_counts, player)
        if player == 1:
            our_small, our_medium, our_large, their_small, their_medium, their_large = planes[:6]
        else:
            their_small, their_medium, their_large, our_small, our_medium, our_large = planes[:6]
        # Only player 1 can be to move at ply 100, so the draw has one score per seat.
        contempt = self.contempt * _UNIT
        code, info = engine["search_root"](our_small, our_medium, our_large, their_small, their_medium,
                                           their_large, ply, start_time, self.time_stop, self.time_new_iter,
                                           self.node_limit, self.max_depth,
                                           -contempt if player == 1 else contempt, self.fault_raise_at,
                                           self.fault_exception)
        self.last_info = info
        if self.fault_corrupt:
            return Move((0, 0), (0, 0), 2)
        src, dest, size = self._tables.DECODE[code]
        return Move(src, dest, size)

    def _fallback(self, board, reserves, player, first_move, start_time):
        """Find a fallback move, checking immediate tactics while time remains."""
        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return first_move
        opponent = 3 - player
        safe = []
        unrevealed = []
        for move in moves:
            board_after, reserves_after = copy_state(board, reserves)
            execute_move(board_after, reserves_after, player, move)
            winner = check_winner(board_after, player)
            if winner == player:
                return move
            if winner == opponent:
                continue
            unrevealed.append(move)
            if _clock() - start_time < 1.70:
                lost = False
                for reply in get_valid_moves(board_after, reserves_after, opponent):
                    board_reply, reserves_reply = copy_state(board_after, reserves_after)
                    execute_move(board_reply, reserves_reply, opponent, reply)
                    if check_winner(board_reply, opponent) == opponent:
                        lost = True
                        break
                if not lost:
                    safe.append(move)
                    break
        return (safe or unrevealed or moves)[0]

    def _other_rules_step(self, board, reserves, player, start_time):
        """For rules other than (moves allowed, 4 in a row): a small alpha-beta on the course helpers."""
        deadline = start_time + 1.2
        win_length = int(constants.WIN_LENGTH)
        lines = LINES[win_length]
        ply = 2 * (self._turns - 1) + player - 1
        ply = max(ply, int(16 - reserves[1].sum() - reserves[2].sum()))

        def evaluate(board, player):
            """Line score for `player`: open lines count squared, plus for ours, minus for theirs."""
            score = 0
            top_owner = board[:, :, 2].copy()
            for size in (1, 0):
                layer = board[:, :, size]
                top_owner = np.where(top_owner != 0, top_owner, layer)
            rows = top_owner.tolist()
            for line in lines:
                mine = theirs = 0
                for row, col in line:
                    owner = rows[row][col]
                    if owner == player:
                        mine += 1
                    elif owner == 3 - player:
                        theirs += 1
                    elif owner == 3:
                        mine = theirs = -9
                        break
                if mine > 0 and theirs == 0:
                    score += mine * mine
                elif theirs > 0 and mine == 0:
                    score -= theirs * theirs
            return score

        class HelperTimeout(BaseException):
            """Time is up in the helper search."""
            pass

        def negamax(board, reserves, player, depth, alpha, beta, ply):
            """Plain negamax alpha-beta on the helper functions."""
            if _clock() > deadline:
                raise HelperTimeout
            over, winner, _ = check_endgame(board, reserves, player, ply)
            if over:
                if winner == 0:
                    return 0
                return (100000 - ply) if winner == player else -(100000 - ply)
            if depth <= 0:
                return evaluate(board, player)
            if must_pass(board, reserves, player):
                return -negamax(board, reserves, 3 - player, depth - 1, -beta, -alpha, ply + 1)
            best_score = -1000000
            for move in get_valid_moves(board, reserves, player):
                board_after, reserves_after = copy_state(board, reserves)
                execute_move(board_after, reserves_after, player, move)
                score = -negamax(board_after, reserves_after, 3 - player, depth - 1, -beta, -alpha, ply + 1)
                if score > best_score:
                    best_score = score
                    if score > alpha:
                        alpha = score
                        if alpha >= beta:
                            break
            return best_score

        moves = get_valid_moves(board, reserves, player)
        best_move = moves[0]
        try:
            for depth in range(1, 8):
                best_score = -1000000
                iteration_best = moves[0]
                for move in moves:
                    board_after, reserves_after = copy_state(board, reserves)
                    execute_move(board_after, reserves_after, player, move)
                    score = -negamax(board_after, reserves_after, 3 - player, depth - 1, -1000000,
                                     -best_score, ply + 1)
                    if score > best_score:
                        best_score = score
                        iteration_best = move
                best_move = iteration_best
                moves.remove(iteration_best)
                moves.insert(0, iteration_best)
                if _clock() - start_time > 0.5:
                    break
        except HelperTimeout:
            pass
        return best_move

    def step(self, board, reserves, player, opponent):
        """Choose a move and use a fallback after an engine failure."""
        start_time = _clock()
        self._turns += 1
        gc.disable()
        move = None
        first_move = None
        try:
            try:
                if not constants.ALLOW_MOVES or constants.WIN_LENGTH != 4:
                    move = self._other_rules_step(board, reserves, player, start_time)
                else:
                    first_move = get_valid_moves(board, reserves, player)[0]
                    move = self._choose_move(board, reserves, player, start_time)
            except MemoryError:
                try:
                    # gc is off and the engine's closures form cycles: empty its tables before dropping it.
                    if self._engine is not None:
                        self._engine["clear_tables"]()
                except Exception:
                    pass
                self._engine = None
                self._engine_key = None
                self.last_info = {"error": "MemoryError"}
            except Exception as error:
                self.last_info = {"error": repr(error)}
            if move is None or not check_move_validity(board, reserves, player, move):
                try:
                    move = self._fallback(board, reserves, player, first_move, start_time)
                except Exception:
                    move = first_move
                if move is None:
                    move = get_valid_moves(board, reserves, player)[0]
        finally:
            gc.enable()
        return move
