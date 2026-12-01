"""final v4b"""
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
_EVAL_CACHE_CAP = 1200000
_QUIESCENCE_PLIES = 4
_QUIESCENCE_PLY_GUARD = 40
_SMOTHER = (120, 60, 30, 15, 6)
_KILL_SETS = 60

# Tapered evaluation reference: https://github.com/AndyGrant/Ethereal/blob/master/src/evaluate.c
_WEIGHTS = (
    ('E1_open_two', 128, 128),
    ('E2_fork_square', 400, 400),
    ('E3_dead_three', 160, 160),
    ('E4a_large_line', 96, 96),
    ('E4b_fortress', 2400, 2400),  # replaced by StudentAgent.e4b (40 points)
    ('E5_key_cell', 16, 16),
    ('E6a_reserve_large', 192, 64),
    ('E6b_reserve_other', 32, 32),
    ('E7_free_large', 96, 96),
    ('E8_mobility', 8, 16),
    ('E9_pinned', -160, -160),
    ('E10_buried', -48, -48),
    ('E11_battery', 48, 96),
    ('E12_tempo', 128, 128),
)

# Weight tuning reference: https://github.com/AndyGrant/Ethereal/blob/master/src/tuner.c
_WEIGHTS_L = (
    ('E1_open_two', 26, 25),
    ('E2_fork_square', -10, 43),
    ('E3_dead_three', 57, 5),
    ('E4a_large_line', 57, 12),
    ('E4b_fortress', 2400, 2400),  # replaced by StudentAgent.e4b (40 points)
    ('E5_key_cell', 11, 4),
    ('E6a_reserve_large', 378, 56),
    ('E6b_reserve_other', 255, 48),
    ('E7_free_large', 78, 128),
    ('E8_mobility', 4, 20),
    ('E9_pinned', 21, -12),
    ('E10_buried', -86, 5),
    ('E11_battery', -29, 212),
    ('E12_tempo', 162, 17),
)


_SWITCHES = ("rfp_margins", "rfp_safe", "tt_shared", "lmp_fork", "fut_margins", "sib_after", "sib_margin",
             "nmp_r", "nmp_depth", "nmp_guard", "prune_soft", "tnode_sort", "tnode_lmr", "etc_depth",
             "iir_depth", "lmr_a", "lmr_b", "lmr_start", "lmr_min", "lmr_d2", "lmr_tact", "lmr_hist",
             "lmr_pv", "lmr_root", "use_cm", "use_ch", "ext_n", "asp_window", "root_sort", "hist_keep")


class SearchTimeout(BaseException):
    """The clock or the node limit ran out. A BaseException, so `except Exception` does not catch it."""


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

        # Move encoding reference: https://github.com/official-stockfish/Stockfish/blob/master/src/types.h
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

        # Search reference: https://github.com/AndyGrant/Ethereal/blob/master/src/search.c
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
        # Blocking sets: three free cells that together touch every live line.
        freeCells = [i for i in range(16) if free >> i & 1]
        liveLines = [line for line in tables.line_masks if line & free == line]
        blockingSets = []
        for first in range(len(freeCells)):
            for second in range(first + 1, len(freeCells)):
                for third in range(second + 1, len(freeCells)):
                    cellSet = 1 << freeCells[first] | 1 << freeCells[second] | 1 << freeCells[third]
                    if all(cellSet & line for line in liveLines):
                        blockingSets.append(cellSet)
        # BREAKS_FORTRESS[mask] = 1: larges on mask touch every blocking set, so no fortress.
        breaksFortress = np.ones(65536, dtype=np.int64)
        for cellSet in blockingSets:
            breaksFortress &= ((boardConfig & cellSet) != 0).astype(np.int64)
        self.BREAKS_FORTRESS = breaksFortress.tolist()
        self.BLOCKING_SETS = blockingSets


# Alpha-beta reference (Knuth and Moore, 1975): https://doi.org/10.1016/0004-3702(75)90019-3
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
    WIN_IN_3 = _WIN_SCORE - 1
    EVAL_CLIP = _EVAL_CLIP
    NEG_CLIP = -_EVAL_CLIP
    NEG_BAND = -_MATE_BAND
    THREAT_PENALTY = config["threat_penalty"] * _UNIT
    weights = config["weights_l"] if start_large < 3 else config["weights"]
    WEIGHT_ROWS = [tuple(weight[1] * phase + weight[2] * (16 - phase) for weight in weights)
                   for phase in range(17)]
    # Smother: tempo stock = free small and medium tops plus the reserve (three larges only).
    SMOTHER_ON = config["use_smother"] and start_large >= 3
    SMOTHER_SCORE = [points * _UNIT for points in config["smother"]]
    SMOTHER_SCORE += [0] * (17 - len(SMOTHER_SCORE))
    KILL_SET_SCORE = config["kill_sets"] * _UNIT if SMOTHER_ON else 0
    BREAKS_FORTRESS = live.BREAKS_FORTRESS

    use_tt, use_lmr, use_pvs = config["use_tt"], config["use_lmr"], config["use_pvs"]
    use_mdp, use_ext, use_lmp = config["use_mdp"], config["use_ext"], config["use_lmp"]
    use_ab, tt_exact = config["use_ab"], config["tt_exact"]
    use_prove, prove_share, prove_horizon = config["use_prove"], config["prove_share"], \
        config["prove_horizon"]
    prove_min_ply = config["prove_min_ply"]
    use_veto, veto_share, veto_horizon = config["use_veto"], config["veto_share"], config["veto_horizon"]
    veto_min_ply, veto_moves = config["veto_min_ply"], config["veto_moves"]
    use_trap, trap_share, trap_margin = config["use_trap"], config["trap_share"], \
        config["trap_margin"] * _UNIT
    trap_cands, trap_less, trap_cap, trap_gain = config["trap_cands"], config["trap_less"], \
        config["trap_cap"], config["trap_gain"]
    trap_min_ply, trap_lo, trap_hi = config["trap_min_ply"], config["trap_lo"] * _UNIT, \
        config["trap_hi"] * _UNIT
    use_hist, use_kill = config["use_hist"], config["use_kill"]
    quiescence_limit = -config["q_plies"] if config["use_qs"] else 0
    quiescence_guard = config["q_guard"]
    tt_cap = config["tt_cap"]
    eval_cache_cap = config["ev_cap"]
    LMP_LIMIT = config["lmp_limits"]
    HUGE = 4 * _WIN_SCORE
    # Selective search margins and switches; each default gives the tested tree.
    RFP_MARGIN = [HUGE] * 128
    for depth, margin in enumerate(config["rfp_margins"]):
        if margin >= 0:
            RFP_MARGIN[depth] = margin * _UNIT
    FUTILITY_MARGIN = [HUGE] * 128
    for depth, margin in enumerate(config["fut_margins"]):
        if margin > 0:
            FUTILITY_MARGIN[depth] = margin * _UNIT
    RFP_MARGIN_1, FUTILITY_MARGIN_1 = RFP_MARGIN[1], FUTILITY_MARGIN[1]
    sib_after = config["sib_after"] if config["sib_after"] > 0 else 1000
    sib_margin = config["sib_margin"] * _UNIT
    LMP_LIMIT_1 = LMP_LIMIT[1] if use_lmp else 1000
    prune_at_depth_1 = use_lmp or config["sib_after"] > 0 or FUTILITY_MARGIN_1 < HUGE or RFP_MARGIN_1 < HUGE
    static_at_depth_1 = FUTILITY_MARGIN_1 < HUGE or RFP_MARGIN_1 < HUGE
    static_max_depth = 0
    for depth in range(2, 128):
        if RFP_MARGIN[depth] < HUGE or FUTILITY_MARGIN[depth] < HUGE:
            static_max_depth = depth
    rfp_safe = config["rfp_safe"]
    lmp_fork = config["lmp_fork"]
    tt_shared = config["tt_shared"]
    SHARED_TT = [{}, {}]
    SHARED_TT_LIMIT = 84
    prune_soft = config["prune_soft"]
    tnode_sort = config["tnode_sort"]
    tnode_lmr = config["tnode_lmr"]
    nmp_r = config["nmp_r"]
    nmp_depth = config["nmp_depth"]
    nmp_guard = config["nmp_guard"]
    etc_depth = config["etc_depth"] if config["etc_depth"] > 0 else 1000
    iir_depth = config["iir_depth"] if config["iir_depth"] > 0 else 1000
    lmr_start = config["lmr_start"]
    lmr_d2 = config["lmr_d2"]
    lmr_tact = config["lmr_tact"]
    lmr_hist = config["lmr_hist"]
    lmr_pv = config["lmr_pv"]
    lmr_root = config["lmr_root"]
    lmr_min = config["lmr_min"]
    use_cm = config["use_cm"]
    use_ch = config["use_ch"]
    ext_n = config["ext_n"]
    use_qfork = config["use_qfork"]
    aspiration_window = config["asp_window"] * _UNIT
    root_sort = config["root_sort"]
    hist_keep = config["hist_keep"]
    if (config["lmr_a"], config["lmr_b"]) != (0.7844, 2.4696):
        logs = [0.0] + [math.log(i) for i in range(1, 200)]
        lmr_rows = [[0] * 200]
        for depth in range(1, 64):
            lmr_rows.append([0]
                            + [int(config["lmr_a"] + logs[depth] * logs[i] / config["lmr_b"])
                               for i in range(1, 200)])
        lmr_rows.extend([lmr_rows[63]] * 64)
        LMR = lmr_rows
    LAST_MOVE = [0] * 103
    COUNTER_MOVE = [[-1] * 817, [-1] * 817]
    CONTEXT_HISTORY = [[[0] * 816 for _ in range(16)] for _ in range(2)] if use_ch else None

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
    PRIOR_ORDER = PRIOR.__getitem__
    # Proof-number search state; prove_win sets it again for each search.
    attacker_key_change, defender_key_change = XK[0], XK[1]
    proof_budget = 64
    proof_nodes = 0
    proof_deadline = 0.0
    proof_cap = 0
    PROOF_INF = 1 << 40
    PROOF_QUIET = config.get("pf_quiet", 6)
    PROOF_QUIET_DN = config.get("pf_qdn", 8)
    PROOF_EPS = config.get("pf_eps", 1)
    PROOF_CAP = config.get("pf_cap", 150000)
    PROOF_INIT = config.get("pf_init", 0)
    PROOF_QUIET_DIV = config.get("pf_qdiv", 2)
    PROOF_DEFENCE_INIT = config.get("pf_dinit", 0)
    PROOF_QUIET_STEP = config.get("pf_qstep", 0)
    PROOF_SINGLE_THREAT = config.get("pf_t1", 0)
    proof_root = 0
    PROOF_TABLES = [[{} for _ in range(103)], [{} for _ in range(103)]]
    proof_table = PROOF_TABLES[0]
    proof_limit = 100

    # Time management reference: https://github.com/official-stockfish/Stockfish/blob/master/src/timeman.cpp
    def check_time():
        """Every 64 nodes: stop at the deadline or node cap; early in a step, clear tables past their cap."""
        nonlocal node_budget, nodes_done
        nodes_done += 64
        node_budget = 64
        if _clock() > deadline or nodes_done >= node_cap:
            raise SearchTimeout
        # Trim early in a step only: freeing a full table can take long on a busy CPU.
        if not nodes_done & 4095 and _clock() < deadline - 0.7:
            if sum(map(len, TT)) + len(SHARED_TT[0]) + len(SHARED_TT[1]) > tt_cap:
                for table in TT:
                    table.clear()
                SHARED_TT[0].clear()
                SHARED_TT[1].clear()
            if len(EVAL_CACHE[0]) + len(EVAL_CACHE[1]) > eval_cache_cap:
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

    # Killer move reference (Akl and Newborn, 1977): https://doi.org/10.1145/800179.810240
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

    # History heuristic reference (Schaeffer, 1989): https://doi.org/10.1109/34.42858
    def update_history(history, move, depth, tried):
        """History with gravity: the cutoff move gains a bonus, the moves tried before it lose one."""
        bonus = HISTORY_BONUS[depth]
        value = history[move]
        history[move] = value + bonus - ((value - PRIOR[move]) * bonus >> 14)
        for tried_move in tried:
            value = history[tried_move]
            history[tried_move] = value - bonus - ((value - PRIOR[tried_move]) * bonus >> 14)

    def update_context_history(history, move, depth, tried):
        """The same update for the context history, centred on 0."""
        bonus = HISTORY_BONUS[depth]
        value = history[move]
        history[move] = value + bonus - (value * bonus >> 14)
        for tried_move in tried:
            value = history[tried_move]
            history[tried_move] = value - bonus - (value * bonus >> 14)

    def wins_by_fork(our_small, our_medium, our_large, their_small, their_medium, their_large, fork_cells,
                     our_tops, their_tops, large_targets, medium_targets, our_medium_tops, our_small_tops,
                     their_win_cells):
        """True if a move onto fork_cells leaves them no defence (a win in 3 plies). False means unknown."""
        no_medium = NOT[our_medium | their_medium]
        our_on_theirs = (our_large & (their_medium | (their_small & no_medium))) \
            | (our_medium_tops & their_small)
        they_have_large = BC[their_large] < start_large
        for move \
                in moves_to_cells(fork_cells, BC[our_large] < start_large, BC[our_medium] < start_medium,
                                  BC[our_small] < start_small, our_large, our_medium_tops, our_small_tops,
                                  large_targets, medium_targets,
                                  FN[our_large | their_large | our_medium | their_medium | our_small
                                     | their_small], our_on_theirs, their_win_cells & our_on_theirs,
                                  their_tops, PRIOR_ORDER):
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
            new_large_blocked = new_large | their_large
            new_medium_blocked = new_large_blocked | new_medium | their_medium
            new_large_targets = FN[new_large_blocked]
            new_medium_targets = FN[new_medium_blocked]
            new_tops = new_large | (new_medium & new_large_targets) | (new_small & new_medium_targets)
            new_win_cells = COMPLETE[new_tops]
            win_cells = new_win_cells & new_large_targets
            if not win_cells:
                continue
            their_new_tops = their_large | (their_medium & new_large_targets) \
                | (their_small & new_medium_targets)
            if not can_win_now(new_small, new_medium, new_large, their_small, their_medium, their_large,
                               win_cells, new_tops, their_new_tops, new_large_targets):
                continue
            their_new_win_cells = COMPLETE[their_new_tops] & new_large_targets
            if their_new_win_cells \
                    and (they_have_large
                         or can_win_now(their_small, their_medium, their_large, new_small, new_medium,
                                        new_large, their_new_win_cells, their_new_tops, new_tops,
                                        new_large_targets)):
                continue
            for _ \
                    in defences(their_small, their_medium, their_large, new_small, new_medium, new_large,
                                their_new_tops, new_tops, new_win_cells, new_large_targets,
                                new_medium_targets, their_medium & new_large_targets,
                                their_small & new_medium_targets, new_medium & new_large_targets,
                                new_small & new_medium_targets):
                break
            else:
                return True
        return False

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
                if score > EVAL_CLIP:
                    score = child_ply + 1 - WIN_SCORE if score == WIN_SCORE else child_ply + 3 - WIN_SCORE
                else:
                    score = -score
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
        # Static evaluation (features E1-E12), from our side.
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
        our_fork_cells = 0
        forks = LS2[our_twos]
        if forks:
            forks &= NOT[our_tops]
            if forks and (n_our_large < start_large or our_free_large):
                fork_term = 2 * bit_count[forks]
                our_fork_cells = forks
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
        if SMOTHER_ON:
            score += (SMOTHER_SCORE[bit_count[their_small_tops] + bit_count[their_medium_tops] + 8
                                    - n_their_small - n_their_medium - n_their_large]
                      - SMOTHER_SCORE[bit_count[our_small_tops] + bit_count[our_medium_tops] + 8 - n_our_small
                                      - n_our_medium - n_our_large]
                      + KILL_SET_SCORE * (BREAKS_FORTRESS[our_large] - BREAKS_FORTRESS[their_large]))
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
        if use_qfork and score < beta and not penalty and ply <= 97:
            if depth < 0 and use_qfork > 1:
                our_fork_cells = LS1[our_twos] & NOT[our_tops]
            if our_fork_cells \
                    and wins_by_fork(our_small, our_medium, our_large, their_small, their_medium, their_large,
                                     our_fork_cells, our_tops, their_tops, large_targets, medium_targets,
                                     our_medium_tops, our_small_tops, their_win_cells):
                if ply <= 88:
                    EVAL_CACHE[ply & 1][key] = WIN_IN_3
                return WIN_SCORE - ply - 3
        if not penalty and ply <= 88:
            EVAL_CACHE[ply & 1][key] = score
        return score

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
        if tnode_sort and len(moves) > 1:
            moves.sort(key=HISTORY_KEY[ply & 1], reverse=True)
        if tt_move >= 0 and moves[0] != tt_move and tt_move in moves:
            moves.remove(tt_move)
            moves.insert(0, tt_move)
        child_depth = depth - 1
        if use_ext and len(moves) <= ext_n:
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
            LAST_MOVE[ply] = move
            if child_depth <= 0:
                score = cached(child_key)
                if score is not None:
                    node_budget -= 1
                    if not node_budget:
                        check_time()
                    if score > EVAL_CLIP:
                        score = child_ply + 1 - WIN_SCORE if score == WIN_SCORE else child_ply + 3 - WIN_SCORE
                    else:
                        score = -score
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
                elif tnode_lmr and move_number > tnode_lmr and child_depth >= 2 and beta - alpha <= 1:
                    score = -(frontier_node if child_depth == 2
                              else alpha_beta)(their_small, their_medium, their_large, new_small, new_medium,
                                               new_large, child_depth - 1, -beta, -alpha, child_ply,
                                               child_key)
                    if score > alpha:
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
            if tt_shared and ply + depth <= SHARED_TT_LIMIT:
                SHARED_TT[ply & 1][key] = (depth,
                                           -1 if best_score <= alpha_start
                                           else (1 if best_score >= beta else 0),
                                           best_score
                                           + (ply if best_score > MATE_BAND
                                              else (-ply if best_score < NEG_BAND else 0)), best_move)
            else:
                TT[ply][key] = (depth, -1 if best_score <= alpha_start else (1 if best_score >= beta else 0),
                                best_score, best_move)
        return best_score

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
        shared = False
        if use_tt:
            if tt_shared and ply < SHARED_TT_LIMIT:
                table = SHARED_TT[ply & 1]
                shared = True
            else:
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
                if shared and (entry_score > MATE_BAND or entry_score < NEG_BAND):
                    if entry_score > 0:
                        entry_score -= ply
                        if entry_score < WIN_SCORE - 100:
                            entry_depth = -1
                    else:
                        entry_score += ply
                        if entry_score > 100 - WIN_SCORE:
                            entry_depth = -1
                if entry_depth == 1 or (entry_depth > 1 and not tt_exact):
                    if entry_bound == 0:
                        return entry_score
                    if entry_bound > 0:
                        if entry_score >= beta:
                            return entry_score
                    elif entry_score <= alpha:
                        return entry_score
        if RFP_MARGIN_1 < HUGE and beta - alpha <= 1 and ply <= 88 and NEG_BAND < alpha and beta < MATE_BAND:
            static_score = EVAL_CACHE[ply & 1].get(key)
            if static_score is not None and static_score != WIN_SCORE and static_score - RFP_MARGIN_1 >= beta:
                return static_score - RFP_MARGIN_1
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
        can_prune = prune_at_depth_1 and beta - alpha <= 1 and NEG_BAND < alpha < MATE_BAND and 100 - ply > 3
        prune_limit = LMP_LIMIT_1 if can_prune else 0
        pruned = False
        if can_prune and static_at_depth_1 and ply <= 88:
            static_score = EVAL_CACHE[ply & 1].get(key)
            if static_score is None:
                static_score = quiescence(our_small, our_medium, our_large, their_small, their_medium,
                                          their_large, 0, alpha, beta, ply, key)
            if static_score - RFP_MARGIN_1 >= beta:
                return static_score - RFP_MARGIN_1
            if static_score + FUTILITY_MARGIN_1 <= alpha:
                prune_limit = 0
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
                if use_cm:
                    other_move = COUNTER_MOVE[ply & 1][LAST_MOVE[ply - 1]]
                    killer_moves = (killer1, killer2, other_move) if other_move >= 0 \
                        and other_move != killer1 and other_move != killer2 else (killer1, killer2)
                else:
                    killer_moves = (killer1, killer2) if killer2 >= 0 else (killer1,)
                # killer_is_legal, inline.
                for other_move in killer_moves:
                    if other_move != tt_move and other_move >= 0:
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
                    if can_prune:
                        battery_sources = (our_large & (our_medium | (our_small & no_medium))) \
                            | (our_medium_tops & our_small)
                if stage == 2:
                    stage_cells = fork_cells
                elif stage == 3:
                    stage_cells = threat_cells
                else:
                    stage_cells = other_cells
                if not stage_cells:
                    continue
                if use_ch:
                    history_row = HISTORY[ply & 1]
                    context_row = CONTEXT_HISTORY[ply & 1][CELL_INDEX[MDST[LAST_MOVE[ply - 1]]]]
                    history_key = lambda move: history_row[move] + context_row[move]
                else:
                    history_key = HISTORY_KEY[ply & 1]
                batch = moves_to_cells(stage_cells, BC[our_large] < start_large,
                                       BC[our_medium] < start_medium, BC[our_small] < start_small, our_large,
                                       our_medium_tops, our_small_tops, large_targets, medium_targets,
                                       small_targets, our_on_theirs, pinned, their_tops, history_key)
                for other_move in searched:
                    if other_move in batch:
                        batch.remove(other_move)
                if not batch:
                    continue
            for move in batch:
                if can_prune and stage == 4 and not MDST[move] & tactical_cells:
                    quiet_count += 1
                    if (quiet_count > prune_limit
                        or (quiet_count > sib_after and best_score + sib_margin <= alpha)) \
                            and best_score > NEG_BAND and not MSRC[move] & battery_sources:
                        pruned = True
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
                            their_fork_cells = 0
                            forks = LS2[their_new_twos]
                            if forks:
                                forks &= NOT[their_new_tops]
                                if forks and (n_their_large < start_large or their_free_large):
                                    fork_term = 2 * bit_count[forks]
                                    their_fork_cells = forks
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
                            if SMOTHER_ON:
                                score += (SMOTHER_SCORE[bit_count[new_small_tops] + bit_count[new_medium_tops]
                                                        + 8 - n_new_small - n_new_medium - n_new_large]
                                          - SMOTHER_SCORE[bit_count[their_new_small_tops]
                                                          + bit_count[their_new_medium_tops] + 8
                                                          - n_their_small - n_their_medium - n_their_large]
                                          + KILL_SET_SCORE * (BREAKS_FORTRESS[their_large]
                                                              - BREAKS_FORTRESS[new_large]))
                            if score > EVAL_CLIP:
                                score = EVAL_CLIP
                            elif score < NEG_CLIP:
                                score = NEG_CLIP
                            if their_fork_cells and use_qfork and score < neg_alpha \
                                    and wins_by_fork(their_small, their_medium, their_large, new_small,
                                                     new_medium, new_large, their_fork_cells, their_new_tops,
                                                     new_tops, new_large_targets, new_medium_targets,
                                                     their_new_medium_tops, their_new_small_tops,
                                                     new_win_cells):
                                child_cache[child_key] = WIN_IN_3
                                score = WIN_SCORE - child_ply - 3
                            else:
                                child_cache[child_key] = score
                elif score > EVAL_CLIP:
                    score = WIN_SCORE - child_ply - 1 if score == WIN_SCORE else WIN_SCORE - child_ply - 3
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
            if use_cm and (stage == 1 or stage == 4):
                COUNTER_MOVE[ply & 1][LAST_MOVE[ply - 1]] = move
            if use_hist:
                if stage == 4:
                    tried = list(killers_tried) + batch[:batch.index(move)]
                    if tried:
                        update_history(HISTORY[ply & 1], move, 1, tried)
                        if use_ch:
                            update_context_history(CONTEXT_HISTORY[ply
                                                                   & 1][CELL_INDEX[MDST[LAST_MOVE[ply - 1]]]],
                                                   move, 1, tried)
                elif stage == 1:
                    tried = batch[:batch.index(move)]
                    if tried:
                        update_history(HISTORY[ply & 1], move, 1, tried)
                        if use_ch:
                            update_context_history(CONTEXT_HISTORY[ply
                                                                   & 1][CELL_INDEX[MDST[LAST_MOVE[ply - 1]]]],
                                                   move, 1, tried)
            break
        if best_move < 0:
            return -(WIN_SCORE - ply - 1)
        if pruned and best_score <= alpha_start and not prune_soft:
            best_score = alpha_start
        if use_tt and (entry is None or entry[0] <= 1):
            table[key] = (1, -1 if best_score <= alpha_start else (1 if best_score >= beta else 0),
                          best_score
                          + (ply if best_score > MATE_BAND else (-ply if best_score < NEG_BAND else 0))
                          if shared else best_score, best_move)
        return best_score

    # Transposition table reference: https://github.com/official-stockfish/Stockfish/blob/master/src/tt.cpp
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
        shared = False
        if use_tt:
            if tt_shared and ply + depth <= SHARED_TT_LIMIT:
                table = SHARED_TT[ply & 1]
                shared = True
            else:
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
                if shared and (entry_score > MATE_BAND or entry_score < NEG_BAND):
                    if entry_score > 0:
                        entry_score -= ply
                        if entry_score < WIN_SCORE - 100:
                            entry_depth = -1
                    else:
                        entry_score += ply
                        if entry_score > 100 - WIN_SCORE:
                            entry_depth = -1
                if entry_depth == depth or (entry_depth > depth and not tt_exact):
                    if entry_bound == 0:
                        return entry_score
                    if entry_bound > 0:
                        if entry_score >= beta:
                            return entry_score
                    elif entry_score <= alpha:
                        return entry_score
        if RFP_MARGIN[depth] < HUGE and not rfp_safe and beta - alpha <= 1 and ply <= 88 \
                and NEG_BAND < alpha and beta < MATE_BAND and 100 - ply > depth + 2:
            static_score = EVAL_CACHE[ply & 1].get(key)
            if static_score is not None and static_score != WIN_SCORE \
                    and static_score - RFP_MARGIN[depth] >= beta:
                return static_score - RFP_MARGIN[depth]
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
        is_pv = beta - alpha > 1
        child_ply = ply + 1
        key_change = XK[ply & 1]
        prune_limit_base = LMP_LIMIT[depth] if use_lmp and depth <= 3 else 1000
        if not is_pv and NEG_BAND < alpha and beta < MATE_BAND and 100 - ply > depth + 2:
            if ply <= 88 and (depth <= static_max_depth or (nmp_r and depth >= nmp_depth)):
                static_score = EVAL_CACHE[ply & 1].get(key)
                if static_score is None:
                    static_score = quiescence(our_small, our_medium, our_large, their_small, their_medium,
                                              their_large, 0, alpha, beta, ply, key)
                if static_score - RFP_MARGIN[depth] >= beta \
                        and (not rfp_safe or not LS2[L2[their_tops] & NOTOUCH[our_large]] & NOT[their_tops]):
                    return static_score - RFP_MARGIN[depth]
                if nmp_r and depth >= nmp_depth and static_score >= beta \
                        and (not nmp_guard or BC[our_large] < start_large or BC[our_medium] < start_medium
                             or BC[our_small] < start_small):
                    reduced_depth = depth - 1 - nmp_r
                    if reduced_depth > 0:
                        score = -(frontier_node if reduced_depth == 1
                                  else alpha_beta)(their_small, their_medium, their_large, our_small,
                                                   our_medium, our_large, reduced_depth, -beta, 1 - beta,
                                                   child_ply, key)
                    else:
                        score = -quiescence(their_small, their_medium, their_large, our_small, our_medium,
                                            our_large, 0, -beta, 1 - beta, child_ply, key)
                    if score >= beta:
                        return score if score < MATE_BAND else beta
                if static_score + FUTILITY_MARGIN[depth] <= alpha:
                    prune_limit_base = 0
            if depth >= etc_depth:
                child_table = SHARED_TT[child_ply & 1] if shared else TT[child_ply]
                if child_table:
                    child_depth = depth - 1
                    for move \
                            in legal_moves(our_small, our_medium, our_large, their_small, their_medium,
                                           their_large):
                        child_entry = child_table.get(key ^ key_change[move])
                        if child_entry is not None and child_entry[0] >= child_depth and child_entry[1] <= 0 \
                                and -child_entry[2] >= beta:
                            entry_score = child_entry[2]
                            if shared and (entry_score > MATE_BAND or entry_score < NEG_BAND):
                                entry_score = entry_score - child_ply if entry_score > 0 \
                                    else entry_score + child_ply
                                if abs(entry_score) < WIN_SCORE - 100 or -entry_score < beta:
                                    continue
                            return -entry_score
        if depth >= iir_depth and tt_move < 0:
            depth -= 1
        alpha_start = alpha
        best_score = -INF
        best_move = -1
        child_depth = depth - 1
        killer1 = KILLER1[ply]
        killer2 = KILLER2[ply]
        pvs_node = is_pv and use_pvs and use_ab
        can_reduce = use_lmr and depth >= lmr_min and not is_pv and 100 - ply > depth
        can_prune = prune_limit_base < 1000 and not is_pv and NEG_BAND < alpha < MATE_BAND \
            and 100 - ply > depth + 2
        prune_limit = prune_limit_base if can_prune else 0
        pruned = False
        reduce_at_depth_2 = lmr_d2 and depth == 2 and not is_pv and 100 - ply > 3
        reduce_pv = lmr_pv and pvs_node and depth >= 3
        searched = [tt_move] if tt_move >= 0 else []
        killers_tried = ()
        masks_ready = False
        quiet_count = 0
        move_number = 0
        child_search = frontier_node if child_depth == 1 else alpha_beta
        cached = EVAL_CACHE[child_ply & 1].get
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
                if use_cm:
                    other_move = COUNTER_MOVE[ply & 1][LAST_MOVE[ply - 1]]
                    if other_move >= 0 and other_move != tt_move and other_move != killer1 \
                            and other_move != killer2 \
                            and killer_is_legal(other_move, our_small, our_medium, our_large, our_medium_tops,
                                                our_small_tops, large_targets, medium_targets, small_targets,
                                                their_win_cells):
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
                    battery_sources = (our_large & (our_medium | (our_small & no_medium))) \
                        | (our_medium_tops & our_small)
                if stage == 2:
                    stage_cells = fork_cells
                elif stage == 3:
                    stage_cells = threat_cells
                else:
                    stage_cells = other_cells
                if not stage_cells:
                    continue
                if use_ch:
                    history_row = HISTORY[ply & 1]
                    context_row = CONTEXT_HISTORY[ply & 1][CELL_INDEX[MDST[LAST_MOVE[ply - 1]]]]
                    history_key = lambda move: history_row[move] + context_row[move]
                else:
                    history_key = HISTORY_KEY[ply & 1]
                batch = moves_to_cells(stage_cells, BC[our_large] < start_large,
                                       BC[our_medium] < start_medium, BC[our_small] < start_small, our_large,
                                       our_medium_tops, our_small_tops, large_targets, medium_targets,
                                       small_targets, our_on_theirs, pinned, their_tops, history_key)
                for other_move in searched:
                    if other_move in batch:
                        batch.remove(other_move)
                if not batch:
                    continue
            for move in batch:
                move_number += 1
                if can_prune and stage == 4 and not MDST[move] & tactical_cells:
                    quiet_count += 1
                    if quiet_count > prune_limit and best_score > NEG_BAND \
                            and not MSRC[move] & battery_sources:
                        if not lmp_fork \
                                or not LS2[L2[our_tops | MDST[move]] & NOTOUCH[their_large]] \
                                & NOT[fork_cells | our_tops | MDST[move]]:
                            pruned = True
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
                LAST_MOVE[ply] = move
                if pvs_node and move_number > 1:
                    score = alpha + 1
                    if reduce_pv and move_number > lmr_start and stage == 4 \
                            and not MDST[move] & tactical_cells and not MSRC[move] & battery_sources:
                        reduction = LMR[depth][move_number] - 1
                        if reduction > depth - 2:
                            reduction = depth - 2
                        if reduction > 0:
                            reduced_depth = child_depth - reduction
                            score = -(frontier_node if reduced_depth == 1
                                      else alpha_beta)(their_small, their_medium, their_large, new_small,
                                                       new_medium, new_large, reduced_depth, -alpha - 1,
                                                       -alpha, child_ply, child_key)
                    if score > alpha:
                        score = -child_search(their_small, their_medium, their_large, new_small, new_medium,
                                              new_large, child_depth, -alpha - 1, -alpha, child_ply,
                                              child_key)
                        if alpha < score < beta:
                            score = -child_search(their_small, their_medium, their_large, new_small,
                                                  new_medium, new_large, child_depth, -beta, -alpha,
                                                  child_ply, child_key)
                # Depth 2, a late quiet move: try its static score first.
                elif reduce_at_depth_2 and move_number > lmr_d2 and stage == 4 \
                        and not MDST[move] & tactical_cells and not MSRC[move] & battery_sources:
                    score = cached(child_key) if child_ply <= 88 else None
                    if score is None:
                        score = -quiescence(their_small, their_medium, their_large, new_small, new_medium,
                                            new_large, 0, -beta, -alpha, child_ply, child_key)
                    else:
                        score = child_ply + 1 - WIN_SCORE if score == WIN_SCORE else -score
                    if score > alpha:
                        score = -child_search(their_small, their_medium, their_large, new_small, new_medium,
                                              new_large, child_depth, -beta, -alpha, child_ply, child_key)
                else:
                    reduction = 0
                    if can_reduce and move_number > lmr_start and stage == 4:
                        if not MDST[move] & tactical_cells:
                            # A lift off our own piece keeps the cell: not a quiet move.
                            if not MSRC[move] & battery_sources:
                                reduction = LMR[depth][move_number]
                                if lmr_hist:
                                    history_gain = HISTORY[ply & 1][move] - PRIOR[move]
                                    if history_gain < -lmr_hist:
                                        reduction += 1
                                    elif history_gain > lmr_hist:
                                        reduction -= 1
                                if reduction > depth - 2:
                                    reduction = depth - 2
                        elif lmr_tact and not MSRC[move] & battery_sources:
                            reduction = LMR[depth][move_number] - lmr_tact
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
                if use_cm:
                    COUNTER_MOVE[ply & 1][LAST_MOVE[ply - 1]] = move
                if use_hist:
                    if stage == 4:
                        tried = list(killers_tried) + batch[:batch.index(move)]
                    elif stage == 1:
                        tried = batch[:batch.index(move)]
                    else:
                        tried = ()
                    if tried or depth > 3:
                        update_history(HISTORY[ply & 1], move, depth, tried)
                        if use_ch:
                            update_context_history(CONTEXT_HISTORY[ply
                                                                   & 1][CELL_INDEX[MDST[LAST_MOVE[ply - 1]]]],
                                                   move, depth, tried)
            break
        if best_move < 0:
            return -(WIN_SCORE - ply - 1)
        if pruned and best_score <= alpha_start and not prune_soft:
            best_score = alpha_start
        if use_tt and (entry is None or entry[0] <= depth):
            table[key] = (depth, -1 if best_score <= alpha_start else (1 if best_score >= beta else 0),
                          best_score
                          + (ply if best_score > MATE_BAND else (-ply if best_score < NEG_BAND else 0))
                          if shared else best_score, best_move)
        return best_score

    def check_proof_time():
        """Every 32 prover nodes: stop at the prover deadline, node cap or table cap."""
        nonlocal proof_budget, proof_nodes
        proof_nodes += 32
        proof_budget = 32
        if _clock() > proof_deadline or proof_nodes >= proof_cap:
            raise SearchTimeout
        if not proof_nodes & 1023 and sum(map(len, proof_table)) > PROOF_CAP:
            raise SearchTimeout

    # Proof-number search reference: https://github.com/nelhage/ultimattt/blob/master/src/lib/prove/dfpn.rs
    def proof_attack(our_small, our_medium, our_large, their_small, their_medium, their_large, ply, key, node,
                     proof_threshold, disproof_threshold):
        """Proof-number search, attacker to move (OR node). node = [pn, dn, children, move, pending]."""
        nonlocal proof_budget
        proof_budget -= 1
        if not proof_budget:
            check_proof_time()
        children = node[2]
        if children is None:
            large_blocked = our_large | their_large
            medium_blocked = large_blocked | our_medium | their_medium
            large_targets = FN[large_blocked]
            medium_targets = FN[medium_blocked]
            our_medium_tops = our_medium & large_targets
            our_small_tops = our_small & medium_targets
            their_medium_tops = their_medium & large_targets
            their_small_tops = their_small & medium_targets
            our_tops = our_large | our_medium_tops | our_small_tops
            their_tops = their_large | their_medium_tops | their_small_tops
            win_cells = COMPLETE[our_tops] & large_targets
            if win_cells \
                    and can_win_now(our_small, our_medium, our_large, their_small, their_medium, their_large,
                                    win_cells, our_tops, their_tops, large_targets):
                node[0] = 0
                node[1] = PROOF_INF
                node[3] = -2
                return
            if ply >= proof_limit - 1:
                node[0] = PROOF_INF
                node[1] = 0
                return
            their_win_cells = COMPLETE[their_tops]
            win_cells = their_win_cells & large_targets
            threatened = win_cells \
                and can_win_now(their_small, their_medium, their_large, our_small, our_medium, our_large,
                                win_cells, their_tops, our_tops, large_targets)
            if threatened:
                candidates = defences(our_small, our_medium, our_large, their_small, their_medium,
                                      their_large, our_tops, their_tops, their_win_cells, large_targets,
                                      medium_targets, our_medium_tops, our_small_tops, their_medium_tops,
                                      their_small_tops)
            else:
                no_medium = NOT[our_medium | their_medium]
                our_on_theirs = (our_large & (their_medium | (their_small & no_medium))) \
                    | (our_medium_tops & their_small)
                threat_cells = LS1[L2[our_tops] & NOTOUCH[their_large]] & NOT[our_tops]
                node[4] = True
                candidates = moves_to_cells(threat_cells, BC[our_large] < start_large,
                                            BC[our_medium] < start_medium, BC[our_small] < start_small,
                                            our_large, our_medium_tops, our_small_tops, large_targets,
                                            medium_targets, FN[medium_blocked | our_small | their_small],
                                            our_on_theirs, their_win_cells & our_on_theirs, their_tops,
                                            PRIOR_ORDER) if threat_cells else ()
            children = []
            child_table = proof_table[ply + 1]
            they_have_large = BC[their_large] < start_large
            key_change = attacker_key_change
            for move in candidates:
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
                new_large_blocked = new_large | their_large
                new_medium_blocked = new_large_blocked | new_medium | their_medium
                new_large_targets = FN[new_large_blocked]
                new_medium_targets = FN[new_medium_blocked]
                new_tops = new_large | (new_medium & new_large_targets) | (new_small & new_medium_targets)
                their_new_tops = their_large | (their_medium & new_large_targets) \
                    | (their_small & new_medium_targets)
                win_cells = COMPLETE[new_tops] & new_large_targets
                if win_cells \
                        and can_win_now(new_small, new_medium, new_large, their_small, their_medium,
                                        their_large, win_cells, new_tops, their_new_tops, new_large_targets):
                    initial_number = 1
                elif threatened:
                    initial_number = 0
                else:
                    continue
                if not threatened:
                    their_new_win_cells = COMPLETE[their_new_tops] & new_large_targets
                    if their_new_win_cells \
                            and (they_have_large
                                 or can_win_now(their_small, their_medium, their_large, new_small, new_medium,
                                                new_large, their_new_win_cells, their_new_tops, new_tops,
                                                new_large_targets)):
                        continue
                child_key = key ^ key_change[move]
                child_entry = child_table.get(child_key)
                if child_entry is None:
                    if not initial_number:
                        initial_number = PROOF_QUIET + PROOF_QUIET_STEP * (ply - proof_root)
                    elif PROOF_SINGLE_THREAT and BC[win_cells] == 1:
                        initial_number = PROOF_SINGLE_THREAT
                    # A threat: its proof number is the number of exact defences.
                    elif PROOF_INIT:
                        initial_number = 0
                        for _ \
                                in defences(their_small, their_medium, their_large, new_small, new_medium,
                                            new_large, their_new_tops, new_tops, COMPLETE[new_tops],
                                            new_large_targets, new_medium_targets,
                                            their_medium & new_large_targets,
                                            their_small & new_medium_targets, new_medium & new_large_targets,
                                            new_small & new_medium_targets):
                            initial_number += 1
                        if not initial_number:
                            node[0] = 0
                            node[1] = PROOF_INF
                            node[3] = move
                            return
                    child_entry = [initial_number, 1, None, -1, False]
                    child_table[child_key] = child_entry
                children.append((move, child_key, child_entry))
            node[2] = children
            if not children and not node[4]:
                node[0] = PROOF_INF
                node[1] = 0
                return
        child_ply = ply + 1
        while True:
            min_pn = PROOF_INF
            second_pn = PROOF_INF
            dn_sum = 0
            best_child = None
            for child in children:
                child_entry = child[2]
                dn_sum += child_entry[1]
                pn = child_entry[0]
                if pn < min_pn:
                    second_pn = min_pn
                    min_pn = pn
                    best_child = child
                elif pn < second_pn:
                    second_pn = pn
            if node[4]:
                quiet_pn = PROOF_QUIET + PROOF_QUIET_STEP * (ply - proof_root)
                if min_pn > quiet_pn:
                    if quiet_pn >= proof_threshold:
                        node[0] = quiet_pn
                        node[1] = dn_sum + PROOF_QUIET_DN
                        return
                    proof_add_quiet(our_small, our_medium, our_large, their_small, their_medium, their_large,
                                    ply, key, node, children)
                    if not children:
                        node[0] = PROOF_INF
                        node[1] = 0
                        return
                    continue
                dn_sum += PROOF_QUIET_DN
            if min_pn == 0:
                node[0] = 0
                node[1] = PROOF_INF
                node[3] = best_child[0]
                node[2] = children = None
                return
            if dn_sum == 0:
                node[0] = PROOF_INF
                node[1] = 0
                node[2] = children = None
                return
            if dn_sum > PROOF_INF:
                dn_sum = PROOF_INF
            if min_pn >= proof_threshold or dn_sum >= disproof_threshold:
                node[0] = min_pn
                node[1] = dn_sum
                return
            move, child_key, child_entry = best_child
            node[0] = min_pn
            node[1] = dn_sum
            size = MSZ[move]
            x_mask = MX[move]
            child_threshold = second_pn + PROOF_EPS if second_pn + PROOF_EPS < proof_threshold \
                else proof_threshold
            if size == 2:
                proof_defend(their_small, their_medium, their_large, our_small, our_medium,
                             our_large ^ x_mask, child_ply, child_key, child_entry, child_threshold,
                             disproof_threshold - dn_sum + child_entry[1])
            elif size == 1:
                proof_defend(their_small, their_medium, their_large, our_small, our_medium ^ x_mask,
                             our_large, child_ply, child_key, child_entry, child_threshold,
                             disproof_threshold - dn_sum + child_entry[1])
            else:
                proof_defend(their_small, their_medium, their_large, our_small ^ x_mask, our_medium,
                             our_large, child_ply, child_key, child_entry, child_threshold,
                             disproof_threshold - dn_sum + child_entry[1])

    def proof_add_quiet(our_small, our_medium, our_large, their_small, their_medium, their_large, ply, key,
                        node, children):
        """Add the attacker's other moves: those that do not lose at once and are not threats."""
        nonlocal proof_budget
        node[4] = False
        existing = {child[0] for child in children}
        child_table = proof_table[ply + 1]
        key_change = attacker_key_change
        they_have_large = BC[their_large] < start_large
        for move in legal_moves(our_small, our_medium, our_large, their_small, their_medium, their_large):
            if move in existing:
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
            new_large_blocked = new_large | their_large
            new_medium_blocked = new_large_blocked | new_medium | their_medium
            new_large_targets = FN[new_large_blocked]
            new_medium_targets = FN[new_medium_blocked]
            their_new_tops = their_large | (their_medium & new_large_targets) \
                | (their_small & new_medium_targets)
            if WIN[their_new_tops]:
                continue
            new_tops = new_large | (new_medium & new_large_targets) | (new_small & new_medium_targets)
            their_new_win_cells = COMPLETE[their_new_tops] & new_large_targets
            if their_new_win_cells \
                    and (they_have_large
                         or can_win_now(their_small, their_medium, their_large, new_small, new_medium,
                                        new_large, their_new_win_cells, their_new_tops, new_tops,
                                        new_large_targets)):
                continue
            child_key = key ^ key_change[move]
            child_entry = child_table.get(child_key)
            if child_entry is None:
                initial_number = PROOF_QUIET + PROOF_QUIET_STEP * (ply - proof_root)
                # A cheap lower estimate of their replies: how forcing a quiet move is.
                if PROOF_QUIET_DIV:
                    new_small_targets = FN[new_medium_blocked | new_small | their_small]
                    n_large_targets = BC[new_large_targets]
                    n_medium_targets = BC[new_medium_targets]
                    n_small_targets = BC[new_small_targets]
                    their_new_medium_tops = their_medium & new_large_targets
                    their_new_small_tops = their_small & new_medium_targets
                    their_on_ours = (their_large
                                     & (new_medium | (new_small & NOT[their_medium | new_medium]))) \
                        | (their_new_medium_tops & new_small)
                    reply_estimate = (BC[their_large & NOT[their_on_ours]]
                                      + (1 if they_have_large else 0)) * n_large_targets \
                        + BC[their_new_medium_tops & NOT[their_on_ours]] * n_medium_targets \
                        + BC[their_new_small_tops] * n_small_targets
                    if BC[their_medium] < start_medium:
                        reply_estimate += n_medium_targets
                    if BC[their_small] < start_small:
                        reply_estimate += n_small_targets
                    reply_estimate //= PROOF_QUIET_DIV
                    if reply_estimate > initial_number:
                        initial_number = reply_estimate
                child_entry = [initial_number, 1, None, -1, False]
                child_table[child_key] = child_entry
            children.append((move, child_key, child_entry))

    def proof_defend(our_small, our_medium, our_large, their_small, their_medium, their_large, ply, key, node,
                     proof_threshold, disproof_threshold):
        """Proof-number search, defender to move (AND node). The defender has no immediate win."""
        nonlocal proof_budget
        proof_budget -= 1
        if not proof_budget:
            check_proof_time()
        children = node[2]
        if children is None:
            if ply >= proof_limit - 1:
                node[0] = PROOF_INF
                node[1] = 0
                return
            large_blocked = our_large | their_large
            medium_blocked = large_blocked | our_medium | their_medium
            large_targets = FN[large_blocked]
            medium_targets = FN[medium_blocked]
            our_medium_tops = our_medium & large_targets
            our_small_tops = our_small & medium_targets
            their_medium_tops = their_medium & large_targets
            their_small_tops = their_small & medium_targets
            our_tops = our_large | our_medium_tops | our_small_tops
            their_tops = their_large | their_medium_tops | their_small_tops
            their_win_cells = COMPLETE[their_tops]
            win_cells = their_win_cells & large_targets
            if win_cells \
                    and can_win_now(their_small, their_medium, their_large, our_small, our_medium, our_large,
                                    win_cells, their_tops, our_tops, large_targets):
                moves = defences(our_small, our_medium, our_large, their_small, their_medium, their_large,
                                 our_tops, their_tops, their_win_cells, large_targets, medium_targets,
                                 our_medium_tops, our_small_tops, their_medium_tops, their_small_tops)
            else:
                moves = legal_moves(our_small, our_medium, our_large, their_small, their_medium, their_large)
                safe_moves = []
                they_have_large = BC[their_large] < start_large
                for move in moves:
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
                    new_large_blocked = new_large | their_large
                    new_medium_blocked = new_large_blocked | new_medium | their_medium
                    new_large_targets = FN[new_large_blocked]
                    new_medium_targets = FN[new_medium_blocked]
                    their_new_tops = their_large | (their_medium & new_large_targets) \
                        | (their_small & new_medium_targets)
                    if WIN[their_new_tops]:
                        continue
                    their_new_win_cells = COMPLETE[their_new_tops] & new_large_targets
                    if their_new_win_cells:
                        new_tops = new_large | (new_medium & new_large_targets) \
                            | (new_small & new_medium_targets)
                        if they_have_large \
                                or can_win_now(their_small, their_medium, their_large, new_small, new_medium,
                                               new_large, their_new_win_cells, their_new_tops, new_tops,
                                               new_large_targets):
                            continue
                    safe_moves.append(move)
                moves = safe_moves
            children = []
            child_table = proof_table[ply + 1]
            key_change = defender_key_change
            if PROOF_DEFENCE_INIT:
                have_large = BC[our_large] < start_large
                for move in moves:
                    child_key = key ^ key_change[move]
                    child_entry = child_table.get(child_key)
                    if child_entry is None:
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
                        new_large_blocked = new_large | their_large
                        new_medium_blocked = new_large_blocked | new_medium | their_medium
                        new_large_targets = FN[new_large_blocked]
                        new_medium_targets = FN[new_medium_blocked]
                        new_tops = new_large | (new_medium & new_large_targets) \
                            | (new_small & new_medium_targets)
                        win_cells = COMPLETE[new_tops] & new_large_targets
                        if win_cells \
                                and can_win_now(new_small, new_medium, new_large, their_small, their_medium,
                                                their_large, win_cells, new_tops,
                                                their_large | (their_medium & new_large_targets)
                                                | (their_small & new_medium_targets), new_large_targets):
                            child_entry = [1, 1, None, -1, False]
                        else:
                            child_entry = [1, PROOF_DEFENCE_INIT, None, -1, False]
                        child_table[child_key] = child_entry
                    children.append((move, child_key, child_entry))
            else:
                for move in moves:
                    child_key = key ^ key_change[move]
                    child_entry = child_table.get(child_key)
                    if child_entry is None:
                        child_entry = [1, 1, None, -1, False]
                        child_table[child_key] = child_entry
                    children.append((move, child_key, child_entry))
            if not children:
                node[0] = 0
                node[1] = PROOF_INF
                return
            node[2] = children
        child_ply = ply + 1
        while True:
            min_dn = PROOF_INF
            second_dn = PROOF_INF
            pn_sum = 0
            best_child = None
            for child in children:
                child_entry = child[2]
                pn_sum += child_entry[0]
                dn = child_entry[1]
                if dn < min_dn:
                    second_dn = min_dn
                    min_dn = dn
                    best_child = child
                elif dn < second_dn:
                    second_dn = dn
            if min_dn == 0:
                node[0] = PROOF_INF
                node[1] = 0
                node[2] = children = None
                return
            if pn_sum == 0:
                node[0] = 0
                node[1] = PROOF_INF
                node[2] = children = None
                return
            if pn_sum > PROOF_INF:
                pn_sum = PROOF_INF
            if pn_sum >= proof_threshold or min_dn >= disproof_threshold:
                node[0] = pn_sum
                node[1] = min_dn
                return
            move, child_key, child_entry = best_child
            node[0] = pn_sum
            node[1] = min_dn
            size = MSZ[move]
            x_mask = MX[move]
            child_threshold = second_dn + PROOF_EPS if second_dn + PROOF_EPS < disproof_threshold \
                else disproof_threshold
            if size == 2:
                proof_attack(their_small, their_medium, their_large, our_small, our_medium,
                             our_large ^ x_mask, child_ply, child_key, child_entry,
                             proof_threshold - pn_sum + child_entry[0], child_threshold)
            elif size == 1:
                proof_attack(their_small, their_medium, their_large, our_small, our_medium ^ x_mask,
                             our_large, child_ply, child_key, child_entry,
                             proof_threshold - pn_sum + child_entry[0], child_threshold)
            else:
                proof_attack(their_small, their_medium, their_large, our_small ^ x_mask, our_medium,
                             our_large, child_ply, child_key, child_entry,
                             proof_threshold - pn_sum + child_entry[0], child_threshold)

    def prove_win(our_small, our_medium, our_large, their_small, their_medium, their_large, ply, until, cap,
                  horizon, attacker_to_move=True):
        """Run depth-first proof-number search with the given expansion horizon."""
        nonlocal proof_table, proof_limit, attacker_key_change, defender_key_change, proof_deadline, \
            proof_cap, proof_nodes, proof_budget, proof_root
        attacker_parity = ply & 1 if attacker_to_move else (ply + 1) & 1
        proof_table = PROOF_TABLES[attacker_parity]
        proof_root = ply
        for table in proof_table:
            if table:
                table.clear()
        attacker_key_change = XK[attacker_parity]
        defender_key_change = XK[attacker_parity ^ 1]
        proof_deadline = until
        proof_cap = cap
        proof_nodes = 0
        proof_budget = 32
        # Stop proof search at the 100-ply cap.
        proof_limit = min(ply + horizon, 99) + 1
        key = position_key(our_small, our_medium, our_large, their_small, their_medium, their_large, ply)
        root_node = [1, 1, None, -1, False]
        proof_table[ply][key] = root_node
        try:
            (proof_attack if attacker_to_move else proof_defend)(our_small, our_medium, our_large,
                                                                 their_small, their_medium, their_large, ply,
                                                                 key, root_node, PROOF_INF, PROOF_INF)
        except SearchTimeout:
            pass
        return root_node[0], root_node[1], root_node[3], proof_nodes + 32 \
            - proof_budget, sum(map(len, proof_table))

    def verify_proof(our_small, our_medium, our_large, their_small, their_medium, their_large, ply, key,
                     until):
        """Replay the proof against every legal reply; timeout raises SearchTimeout."""
        verified = set()
        node_count = 0
        attack_key_change = XK[ply & 1]
        defend_key_change = XK[(ply + 1) & 1]

        def check_attack(our_small, our_medium, our_large, their_small, their_medium, their_large, ply, key):
            """Attacker to move: its stored move must be legal and win against every reply."""
            nonlocal node_count
            if ply > 99:
                return False
            node_count += 1
            if not node_count & 63 and _clock() > until:
                raise SearchTimeout
            node_tag = key | ply << 96
            if node_tag in verified:
                return True
            large_blocked = our_large | their_large
            medium_blocked = large_blocked | our_medium | their_medium
            large_targets = FN[large_blocked]
            medium_targets = FN[medium_blocked]
            our_tops = our_large | (our_medium & large_targets) | (our_small & medium_targets)
            their_tops = their_large | (their_medium & large_targets) | (their_small & medium_targets)
            win_cells = COMPLETE[our_tops] & large_targets
            if win_cells \
                    and can_win_now(our_small, our_medium, our_large, their_small, their_medium, their_large,
                                    win_cells, our_tops, their_tops, large_targets):
                verified.add(node_tag)
                return True
            entry = proof_table[ply].get(key)
            if entry is None or entry[0] != 0:
                return False
            move = entry[3]
            if move < 0 \
                    or move not in legal_moves(our_small, our_medium, our_large, their_small, their_medium,
                                               their_large):
                return False
            new_small, new_medium, new_large = apply_move(move, our_small, our_medium, our_large)
            new_tops, their_new_tops = tops(new_small, new_medium, new_large, their_small, their_medium,
                                            their_large)
            if WIN[their_new_tops] or WIN[new_tops] or ply >= 99:
                return False
            reply_key_base = key ^ attack_key_change[move]
            next_ply = ply + 2
            for reply \
                    in legal_moves(their_small, their_medium, their_large, new_small, new_medium, new_large):
                reply_small, reply_medium, reply_large = apply_move(reply, their_small, their_medium,
                                                                    their_large)
                their_tops_after_reply, our_tops_after_reply = tops(reply_small, reply_medium, reply_large,
                                                                    new_small, new_medium, new_large)
                if WIN[our_tops_after_reply]:
                    continue
                if WIN[their_tops_after_reply]:
                    return False
                if not check_attack(new_small, new_medium, new_large, reply_small, reply_medium, reply_large,
                                    next_ply, reply_key_base ^ defend_key_change[reply]):
                    return False
            verified.add(node_tag)
            return True

        return check_attack(our_small, our_medium, our_large, their_small, their_medium, their_large, ply,
                            key)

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
                    fault_type=RuntimeError, trap_ok=True):
        """Run root tactics, search, win proof, trap search, and veto."""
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
        if len(SHARED_TT[0]) + len(SHARED_TT[1]) > tt_cap * 2 // 3:
            SHARED_TT[0].clear()
            SHARED_TT[1].clear()
        # Keep the tables well under the cap, far plies first.
        if sum(map(len, TT)) > tt_cap * 2 // 3:
            for index in range(min(ply + 8, 102), 102):
                if TT[index]:
                    TT[index] = {}
            if sum(map(len, TT)) > tt_cap * 2 // 3:
                for index in range(102):
                    if TT[index]:
                        TT[index] = {}
        if len(EVAL_CACHE[0]) + len(EVAL_CACHE[1]) > eval_cache_cap * 2 // 3:
            EVAL_CACHE[0].clear()
            EVAL_CACHE[1].clear()
        if hist_keep == 0:
            for history_row in HISTORY:
                for move in range(816):
                    history_row[move] = (history_row[move] + PRIOR[move]) >> 1
        elif hist_keep == 1:
            for history_row in HISTORY:
                for move in range(816):
                    prior = PRIOR[move]
                    history_row[move] = prior + ((history_row[move] - prior) * 3 >> 2)
        elif hist_keep == 2:
            for history_row in HISTORY:
                for move in range(816):
                    prior = PRIOR[move]
                    history_row[move] = prior + ((history_row[move] - prior) >> 2)
        elif hist_keep == 3:
            for history_row in HISTORY:
                history_row[:] = PRIOR
        LAST_MOVE[max(ply - 1, 0)] = 0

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
            info["tt"] = sum(map(len, TT)) + len(SHARED_TT[0]) + len(SHARED_TT[1])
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
        prove_on = use_prove and node_limit <= 0 and max_depth >= 100 and prove_min_ply <= ply <= 97
        veto_on = use_veto and node_limit <= 0 and max_depth >= 100 and veto_min_ply <= ply <= 96
        # The prover, the trap step and the veto run after the search, in time taken from it.
        reserved = 0.0
        if prove_on:
            reserved += prove_share * time_stop
        if veto_on:
            reserved += veto_share * time_stop
        # Reserve 14% when the trap step is eligible.
        trap_on = trap_ok and use_trap and node_limit <= 0 and max_depth >= 100 and trap_min_ply <= ply <= 95
        if trap_on:
            reserved += trap_share * time_stop
        if reserved:
            deadline -= reserved
            time_new_iter -= reserved
        depth_limit = min(max_depth, 100 - ply)
        child_ply = ply + 1
        partial = False
        iter_move = -1
        iter_score = -INF
        scores = {}
        pending_move = -1
        pending_score = -INF
        score_by_depth = {}
        root_masks = 0
        if lmr_root:
            root_masks = root_tactical_masks(our_small, our_medium, our_large, their_small, their_medium,
                                             their_large)
        last_scores = {}
        try:
            while depth <= depth_limit:
                if _clock() - start_time >= time_new_iter or nodes_done + 64 - node_budget >= node_cap:
                    break
                alpha = -INF
                root_beta = INF
                if aspiration_window and depth - 2 in score_by_depth \
                        and -MATE_BAND < score_by_depth[depth - 2] < MATE_BAND:
                    alpha = score_by_depth[depth - 2] - aspiration_window
                    root_beta = score_by_depth[depth - 2] + aspiration_window
                while True:
                    alpha_start = alpha
                    iter_move = -1
                    iter_score = -INF
                    scores = {}
                    node_counts = {}
                    child_depth = depth - 1
                    for index, move in enumerate(moves):
                        new_small, new_medium, new_large = apply_move(move, our_small, our_medium, our_large)
                        child_key = root_key ^ key_change[move]
                        LAST_MOVE[ply] = move
                        nodes_before = nodes_done - node_budget
                        # A position we already made counts for less, more each time.
                        penalty = min(played_positions.get(child_key, 0), 4) * repeat_penalty
                        # Penalties apply to heuristic scores only, never to a proven bound.
                        alpha_rep = alpha + penalty if -MATE_BAND < alpha < MATE_BAND else alpha
                        beta_rep = root_beta + penalty if -MATE_BAND < root_beta < MATE_BAND else root_beta
                        if child_depth > 0:
                            child_search = frontier_node if child_depth == 1 else alpha_beta
                            if index == 0 or not use_pvs or not use_ab:
                                score = -child_search(their_small, their_medium, their_large, new_small,
                                                      new_medium, new_large, child_depth, -beta_rep,
                                                      -alpha_rep, child_ply, child_key)
                            else:
                                score = alpha_rep + 1
                                if lmr_root and index >= lmr_root and child_depth >= 2 \
                                        and not MDST[move] & root_masks[0] and not MSRC[move] & root_masks[1]:
                                    score = -(frontier_node if child_depth == 2
                                              else alpha_beta)(their_small, their_medium, their_large,
                                                               new_small, new_medium, new_large,
                                                               child_depth - 1, -alpha_rep - 1, -alpha_rep,
                                                               child_ply, child_key)
                                if score > alpha_rep:
                                    score = -child_search(their_small, their_medium, their_large, new_small,
                                                          new_medium, new_large, child_depth, -alpha_rep - 1,
                                                          -alpha_rep, child_ply, child_key)
                                    if alpha_rep < score < beta_rep:
                                        # A fail-high above the mate band already proves a win: keep it.
                                        if score > MATE_BAND:
                                            pending_move = move
                                            pending_score = score
                                        score = -child_search(their_small, their_medium, their_large,
                                                              new_small, new_medium, new_large, child_depth,
                                                              -beta_rep, -alpha_rep, child_ply, child_key)
                                        pending_move = -1
                        else:
                            score = -quiescence(their_small, their_medium, their_large, new_small, new_medium,
                                                new_large, 0, -beta_rep, -alpha_rep, child_ply, child_key)
                        if penalty and -MATE_BAND < score < MATE_BAND:
                            score -= penalty
                        scores[move] = score
                        node_counts[move] = nodes_done - node_budget - nodes_before
                        if score > iter_score and (index == 0 or score > alpha_start):
                            iter_score = score
                            iter_move = move
                            if use_ab and score > alpha:
                                alpha = score
                                if score >= root_beta:
                                    break
                    # Failed high: better than the last iteration's best.
                    if iter_score >= root_beta and root_beta < INF:
                        best_move = iter_move
                        moves.remove(iter_move)
                        moves.insert(0, iter_move)
                        root_beta = INF
                        alpha = alpha_start
                        continue
                    if iter_score <= alpha_start and alpha_start > -INF:
                        alpha = -INF
                        continue
                    break
                if root_sort == 1 and len(moves) > 1:
                    moves = sorted(moves, key=node_counts.__getitem__, reverse=True)
                else:
                    moves = sorted(moves, key=scores.__getitem__, reverse=True)
                if moves[0] != iter_move:
                    moves.remove(iter_move)
                    moves.insert(0, iter_move)
                best_move = iter_move
                best_score = iter_score
                done_depth = depth
                score_by_depth[depth] = iter_score
                iter_move = -1
                last_scores = scores
                if abs(best_score) > MATE_BAND and depth >= WIN_SCORE - abs(best_score) - ply:
                    break
                depth += 1
        except SearchTimeout:
            if pending_move >= 0 and pending_score > iter_score:
                iter_move = pending_move
                iter_score = pending_score
            if iter_move >= 0 and iter_move != best_move:
                partial = True
                best_move = iter_move
                best_score = iter_score
            elif iter_move >= 0:
                best_score = iter_score
            # Only losses so far: try a move this depth missed that the last depth did not refute.
            if iter_move >= 0 and iter_score < NEG_BAND:
                for move in moves:
                    if move not in scores and last_scores.get(move, 0) >= NEG_BAND:
                        partial = True
                        best_move = move
                        best_score = last_scores.get(move, 0)
                        break
        # Python 3.11 can raise SystemError instead of MemoryError when memory runs out.
        except (MemoryError, SystemError):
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
        kind = "search"
        if reserved and abs(best_score) <= MATE_BAND:
            try:
                end_time = start_time + time_stop
                if prove_on:
                    until = min(_clock() + prove_share * time_stop, end_time)
                    proof_number, _, move, count, _ = prove_win(our_small, our_medium, our_large, their_small,
                                                                their_medium, their_large, ply, until,
                                                                1 << 60, prove_horizon)
                    info["pf_nodes"] = count
                    if proof_number == 0:
                        info["pf_proved"] = True
                        if move >= 0 \
                                and verify_proof(our_small, our_medium, our_large, their_small, their_medium,
                                                 their_large, ply, root_key, end_time):
                            best_move = move
                            kind = "proof"
                            best_score = WIN_SCORE - ply - 3
                        else:
                            info["pf_rejected"] = True
                # Count hidden losing replies before vetoing.
                if trap_on and kind != "proof" and not partial and len(moves) > 1 \
                        and trap_lo <= best_score <= trap_hi and done_depth - 1 - trap_less >= 1:
                    now = _clock()
                    trap_end = min(now + trap_share * time_stop,
                                   end_time - (veto_share * time_stop if veto_on else 0.0))
                    trap_threshold = best_score - trap_margin
                    trap_depth = done_depth - 1 - trap_less
                    trap_moves = []
                    saved_deadline = deadline
                    deadline = now + 0.4 * (trap_end - now)
                    try:
                        for move in moves:
                            if move == best_move:
                                continue
                            if len(trap_moves) >= trap_cands:
                                break
                            child_key = root_key ^ key_change[move]
                            if played_positions.get(child_key, 0):
                                continue
                            new_small, new_medium, new_large = apply_move(move, our_small, our_medium,
                                                                          our_large)
                            LAST_MOVE[ply] = move
                            score = -(frontier_node if trap_depth == 1
                                      else alpha_beta)(their_small, their_medium, their_large, new_small,
                                                       new_medium, new_large, trap_depth, -trap_threshold,
                                                       1 - trap_threshold, child_ply, child_key)
                            if trap_threshold <= score < MATE_BAND:
                                trap_moves.append(move)
                    except SearchTimeout:
                        pass
                    deadline = saved_deadline
                    info["trap_cands"] = len(trap_moves)
                    info["trap_s"] = _clock() - now
                    if trap_moves:
                        trap_counts = []
                        try:
                            for move in [best_move] + trap_moves:
                                new_small, new_medium, \
                                    new_large = apply_move(move, our_small, our_medium, our_large)
                                winning_reply, replies, \
                                    _ = classify_root_moves(their_small, their_medium, their_large, new_small,
                                                            new_medium, new_large, child_ply)
                                if winning_reply >= 0:
                                    trap_counts.append(-1)
                                    continue
                                count = 0
                                for reply in replies:
                                    if _clock() >= trap_end:
                                        raise SearchTimeout
                                    reply_small, reply_medium, \
                                        reply_large = apply_move(reply, their_small, their_medium,
                                                                 their_large)
                                    proof_number, _, _, trap_nodes, \
                                        _ = prove_win(new_small, new_medium, new_large, reply_small,
                                                      reply_medium, reply_large, ply + 2, trap_end, trap_cap,
                                                      prove_horizon)
                                    info["trap_nodes"] = info.get("trap_nodes", 0) + trap_nodes
                                    if proof_number == 0:
                                        count += 1
                                trap_counts.append(count)
                        except SearchTimeout:
                            pass
                        info["trap_counts"] = tuple(trap_counts)
                        info["trap_s"] = _clock() - now
                        if len(trap_counts) > 1 and trap_counts[0] >= 0:
                            best_count = max(trap_counts[1:])
                            if best_count - trap_counts[0] >= trap_gain:
                                trap_move = trap_moves[trap_counts.index(best_count, 1) - 1]
                                info["trap"] = (best_move, trap_move, trap_counts[0], best_count)
                                best_move = trap_move
                                best_score = trap_threshold
                # Veto: if they have a forced win after our move, play the next move that is not refuted.
                if veto_on and kind != "proof":
                    veto_order = [best_move] + [move for move in moves if move != best_move]
                    refuted = 0
                    claim_pending = False
                    try:
                        for move in veto_order[:veto_moves]:
                            now = _clock()
                            if now >= end_time:
                                break
                            new_small, new_medium, new_large = apply_move(move, our_small, our_medium,
                                                                          our_large)
                            child_key = root_key ^ key_change[move]
                            until = min(now + (end_time - now) * (0.6 if refuted else 1.0), end_time)
                            proof_number, _, _, count, _ = prove_win(their_small, their_medium, their_large,
                                                                     new_small, new_medium, new_large,
                                                                     child_ply, until, 1 << 60, veto_horizon)
                            info["veto_nodes"] = info.get("veto_nodes", 0) + count
                            if proof_number:
                                break
                            claim_pending = True
                            proof_ok = verify_proof(their_small, their_medium, their_large, new_small,
                                                    new_medium, new_large, child_ply, child_key, end_time)
                            claim_pending = False
                            if not proof_ok:
                                break
                            refuted += 1
                    except SearchTimeout:
                        if claim_pending:
                            refuted += 1
                    if 0 < refuted < len(veto_order):
                        info["vetoed"] = refuted
                        info["veto_from"] = best_move
                        best_move = veto_order[refuted]
                        best_score = last_scores.get(best_move, best_score)
            except SearchTimeout:
                pass
            except (MemoryError, SystemError):
                clear_proof_tables()
                info["error"] = "MemoryError"
            except Exception as error:
                info["error"] = repr(error)
        return finish(best_move, kind, done_depth, best_score)

    def clear_proof_tables():
        """Clear the proof-number tables."""
        for side_tables in PROOF_TABLES:
            for table in side_tables:
                table.clear()

    def root_tactical_masks(our_small, our_medium, our_large, their_small, their_medium, their_large):
        """At the root: (cells whose moves count as tactical, sources that keep their cell)."""
        our_tops, their_tops = tops(our_small, our_medium, our_large, their_small, their_medium, their_large)
        large_targets = FN[our_large | their_large]
        not_our_tops = NOT[our_tops]
        our_twos = L2[our_tops] & NOTOUCH[their_large]
        their_twos = L2[their_tops] & NOTOUCH[our_large]
        fork_cells = LS2[our_twos] & not_our_tops
        threat_cells = ((LS2[their_twos] & NOT[their_tops])
                        | (LS1[their_twos | L3[their_tops]] & their_tops)) & NOT[fork_cells]
        no_medium = NOT[our_medium | their_medium]
        return ((LS1[our_twos] & not_our_tops) | threat_cells | their_tops
                | fork_cells), (our_large & (our_medium | (our_small & no_medium))) \
            | (our_medium & large_targets & our_small)

    def clear_tables():
        """Clear every search table (after a memory error)."""
        for table in TT:
            table.clear()
        SHARED_TT[0].clear()
        SHARED_TT[1].clear()
        EVAL_CACHE[0].clear()
        EVAL_CACHE[1].clear()
        clear_proof_tables()

    return {"search_root": search_root, "quiescence": quiescence, "alpha_beta": alpha_beta,
            "can_win_now": can_win_now, "defences": defences, "moves_to_cells": moves_to_cells,
            "legal_moves": legal_moves, "classify_root_moves": classify_root_moves,
            "no_defence_score": no_defence_score, "tops": tops, "position_key": position_key,
            "apply_move": apply_move, "clear_tables": clear_tables, "killer_is_legal": killer_is_legal,
            "wins_by_fork": wins_by_fork, "prove_win": prove_win, "verify_proof": verify_proof,
            "clear_proof_tables": clear_proof_tables, "WIN": WIN, "PROOF_TABLES": PROOF_TABLES,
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
        # Time budget and test hooks (submission values).
        self.time_stop = 1.75           # stop the search this many seconds after the call
        self.time_new_iter = 1.73       # start a new depth only before this
        self.time_hard = 1.95           # time_stop <= max(0.5, this - 2 x _overrun), see _choose_move
        self.node_limit = 0             # > 0: stop after about this many nodes (tests)
        self.max_depth = 100            # depth limit
        self.use_tt = True              # transposition table
        self.use_lmr = True             # late move reductions
        self.use_pvs = True             # principal variation search
        self.use_mdp = True             # mate distance pruning
        self.use_qs = True              # quiescence: search defences at the horizon
        self.use_ext = True             # extend a threatened node with few defences
        self.use_lmp = True             # late move pruning
        self.use_ab = True              # False: plain minimax with the same node rules
        self.use_hist = True            # history move ordering
        self.use_kill = True            # killer moves
        self.tt_exact = False           # True: use a TT entry only at exactly the same depth
        self.q_plies = _QUIESCENCE_PLIES  # extra plies of defences at the horizon
        self.q_guard = _QUIESCENCE_PLY_GUARD  # no defence search this many plies past the root
        self.tt_cap = _TT_CAP           # TT entries before the tables are trimmed
        self.ev_cap = _EVAL_CACHE_CAP   # evaluation cache entries before it is cleared
        self.contempt = _CONTEMPT       # draw score at the ply cap, points
        self.threat_penalty = _THREAT_PENALTY  # unanswered threat at the horizon, points
        self.rep_penalty = _REP_PENALTY  # per earlier visit of a root position, points
        self.lmp_limits = (0, 4, 7, 12)  # quiet moves kept, by remaining depth
        # Selective search switches (the defaults are the submitted setting).
        self.rfp_margins = (-1, 10, 30, 30)  # reverse futility margin by depth, points; -1 off
        self.rfp_safe = False           # no reverse futility while they have a fork square
        self.fut_margins = (0, 0, 0, 0)  # parent futility margin by depth, points; 0 off
        self.sib_after = 0              # depth 1: after this many quiet moves (0 off) ...
        self.sib_margin = 0             # ... stop if best + margin stays at or below alpha
        self.tt_shared = False          # one TT per side to move instead of one per ply
        self.lmp_fork = False           # never prune a quiet move that makes a fork square
        self.nmp_r = 0                  # null move reduction; 0 off
        self.nmp_depth = 3              # smallest depth for a null move
        self.nmp_guard = True           # null move only with a piece in reserve
        self.prune_soft = False         # after pruning, a fail-low returns: True best seen, False alpha
        self.tnode_sort = False         # order the defences of a threatened node by history
        # > 0: later defences of a non-PV threatened node go one ply less first
        self.tnode_lmr = 0
        self.etc_depth = 0              # enhanced transposition cutoffs from this depth; 0 off
        self.iir_depth = 0              # internal iterative reduction from this depth; 0 off
        self.lmr_a = 0.7844             # LMR table: a + ln(depth) * ln(move number) / b
        self.lmr_b = 2.4696
        self.lmr_start = 5              # reduce quiet moves after this many moves
        self.lmr_min = 3                # smallest depth that reduces
        self.lmr_d2 = 0                 # depth 2: after this many moves try the static score first; 0 off
        self.lmr_tact = 0               # > 0: also reduce late tactical moves, this many plies less
        self.lmr_hist = 0               # > 0: one ply more or less beyond this history
        self.lmr_pv = True              # reduce in PV nodes too, one ply less
        self.lmr_root = 6               # > 0: late quiet root moves go one ply less first
        self.use_cm = False             # countermove after the killers
        self.use_ch = False             # add history by the cell of the last move
        self.ext_n = 1                  # extend a threatened node with at most this many defences
        self.asp_window = 0             # root aspiration window, points; 0 off
        self.root_sort = 0              # 1: order root moves by nodes spent
        self.hist_keep = 0              # history between moves: 0 halve, 1 keep 3/4, 2 keep 1/4, 3 reset
        self.weights = _WEIGHTS         # evaluation weights (small or medium removed)
        self.weights_l = _WEIGHTS_L     # evaluation weights (large removed)
        self.use_smother = True         # smother and kill-set terms (three larges each)
        self.smother = _SMOTHER         # smother score by tempo stock
        self.kill_sets = _KILL_SETS     # kill-set term, points
        self.e4b = 40                   # fortress weight in points, replaces the table value
        self.use_prove = True           # win prover at the root, after the search
        self.prove_share = 0.10         # ... with this share of time_stop
        self.prove_horizon = 16         # ... for a win within this many plies
        self.prove_min_ply = 8          # ... from this ply on
        self.use_veto = True            # veto: prove their win after our chosen move
        self.veto_share = 0.12          # ... with this share of time_stop
        self.veto_horizon = 16          # ... within this many plies
        self.veto_min_ply = 7           # ... from this ply on
        self.veto_moves = 8             # ... testing at most this many moves
        self.use_trap = True            # trap step: a near-best move with more hidden losing replies
        self.trap_share = 0.14          # ... with this share of time_stop
        self.trap_margin = 15           # points a trap move may be below the best move
        self.trap_cands = 3             # moves compared with the best move
        self.trap_less = 2              # plies shallower than the finished depth
        self.trap_cap = 60              # prover nodes per reply
        self.trap_gain = 1              # extra losing replies needed to switch
        self.trap_min_ply = 8           # from this ply on
        self.trap_lo = -100             # only while the best score is in [trap_lo, trap_hi] points
        self.trap_hi = 300
        self.trap_fast = 1.0            # only if their median move time (last 9) is below this; 0 always
        self.pf_quiet = 6               # proof search: first proof number of a quiet move
        self.pf_qdn = 8                 # proof search: disproof number for pending quiet moves
        self.pf_eps = 1                 # proof search: threshold slack
        self.pf_cap = 150000            # proof search: table entry cap
        self.pf_init = 0                # proof search: count defences for a threat's proof number
        self.pf_qdiv = 2                # proof search: divisor of the quiet reply estimate
        self.pf_qstep = 0               # proof search: quiet proof number growth per ply
        self.pf_t1 = 0                  # proof search: proof number of a single threat
        self.use_qfork = False          # check fork squares at the leaves
        self.pf_dinit = 0               # proof search: first disproof number of a defender move
        self.ply_override = None        # int: ply of the next call (tests)
        self.fault_raise_at = 0         # > 0: raise fault_exception after this many nodes (tests)
        self.fault_exception = RuntimeError
        self.fault_corrupt = False      # True: return an illegal move (tests)
        self.last_info = {}             # diagnostics of the last search

        self._turns = 0                 # steps taken this game
        self._last_return = None        # clock when our last step returned
        self._last_gap = None           # elapsed time since our previous return
        self._gap_history = []          # observed gaps in this game
        self._placed = 0                # pieces on the board at the last step
        self._time_stop_used = None     # stop time of this step's search
        self._overrun = 0.0             # worst recent overrun past the stop time, slowly forgotten
        self._tables = _Tables()        # board tables, built once
        self._live = {}                 # free mask -> _LiveTables
        self._engine = None             # engine for the current setup
        self._engine_key = None         # setup and switches of _engine
        # Collect, then freeze, so that a collection between steps has little to walk.
        gc.unfreeze()
        gc.collect()
        gc.freeze()

    def _config(self):
        """The engine configuration from the current switches."""
        weights = tuple(self.weights)
        weights_l = tuple(self.weights_l)
        if self.e4b is not None:
            weights = tuple((weight[0], self.e4b * 16, self.e4b * 16) if weight[0] == "E4b_fortress"
                            else weight for weight in weights)
            weights_l = tuple((weight[0], self.e4b * 16, self.e4b * 16) if weight[0] == "E4b_fortress"
                              else weight for weight in weights_l)
        config = {"use_tt": self.use_tt, "use_lmr": self.use_lmr, "use_pvs": self.use_pvs,
                  "use_mdp": self.use_mdp, "use_qs": self.use_qs, "use_ext": self.use_ext,
                  "use_lmp": self.use_lmp, "use_ab": self.use_ab, "use_hist": self.use_hist,
                  "use_kill": self.use_kill, "tt_exact": self.tt_exact, "q_plies": self.q_plies,
                  "q_guard": self.q_guard, "tt_cap": self.tt_cap, "ev_cap": self.ev_cap,
                  "threat_penalty": self.threat_penalty, "rep_penalty": self.rep_penalty,
                  "lmp_limits": tuple(self.lmp_limits), "weights": weights, "weights_l": weights_l,
                  "use_smother": self.use_smother, "smother": tuple(self.smother),
                  "kill_sets": self.kill_sets, "use_prove": self.use_prove, "prove_share": self.prove_share,
                  "prove_horizon": self.prove_horizon, "prove_min_ply": self.prove_min_ply,
                  "use_veto": self.use_veto, "veto_share": self.veto_share, "veto_horizon": self.veto_horizon,
                  "veto_min_ply": self.veto_min_ply, "veto_moves": self.veto_moves, "use_trap": self.use_trap,
                  "trap_share": self.trap_share, "trap_margin": self.trap_margin,
                  "trap_cands": self.trap_cands, "trap_less": self.trap_less, "trap_cap": self.trap_cap,
                  "trap_gain": self.trap_gain, "trap_min_ply": self.trap_min_ply, "trap_lo": self.trap_lo,
                  "trap_hi": self.trap_hi, "pf_quiet": self.pf_quiet, "pf_qdn": self.pf_qdn,
                  "pf_eps": self.pf_eps, "pf_cap": self.pf_cap, "pf_init": self.pf_init,
                  "pf_dinit": self.pf_dinit, "pf_qdiv": self.pf_qdiv, "use_qfork": self.use_qfork,
                  "pf_qstep": self.pf_qstep, "pf_t1": self.pf_t1}
        config.update((name, getattr(self, name)) for name in _SWITCHES)
        return config

    def _get_engine(self, free, start_counts, player):
        """The engine for this obstacle, piece set, seat and switches; rebuilt only when one changes."""
        engine_key = (free, start_counts, player, self.use_tt, self.use_lmr, self.use_pvs, self.use_mdp,
                      self.use_qs, self.use_ext, self.use_lmp, self.use_ab, self.use_hist, self.use_kill,
                      self.tt_exact, self.q_plies, self.q_guard, self.tt_cap, self.ev_cap,
                      self.threat_penalty, self.rep_penalty, tuple(self.lmp_limits), tuple(self.weights),
                      tuple(self.weights_l), tuple(getattr(self, name) for name in _SWITCHES),
                      self.use_smother, tuple(self.smother), self.kill_sets, self.e4b, self.use_prove,
                      self.prove_share, self.prove_horizon, self.prove_min_ply, self.use_veto,
                      self.veto_share, self.veto_horizon, self.veto_min_ply, self.veto_moves, self.pf_quiet,
                      self.pf_qdn, self.pf_eps, self.pf_cap, self.pf_init, self.pf_dinit, self.pf_qdiv,
                      self.use_qfork, self.pf_qstep, self.pf_t1, self.use_trap, self.trap_share,
                      self.trap_margin, self.trap_cands, self.trap_less, self.trap_cap, self.trap_gain,
                      self.trap_min_ply, self.trap_lo, self.trap_hi)
        if engine_key != self._engine_key:
            live = self._live.get(free)
            if live is None:
                live = _LiveTables(self._tables, free)
                self._live = {free: live}
            config = self._config()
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
        if placed < self._placed or (placed <= 1 and self._turns > 1):
            self._turns = 1
            self._engine_key = None
        if self._turns == 1:
            self._gap_history = []
        elif self._last_gap is not None:
            self._gap_history.append(self._last_gap)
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
        time_stop = self.time_stop
        time_new_iter = self.time_new_iter
        if time_stop <= self.time_hard:
            # Shorten the budget after recent overruns.
            limit = self.time_hard - 2.0 * self._overrun
            if limit < 0.5:
                limit = 0.5
            if limit < time_stop:
                time_new_iter -= time_stop - limit
                time_stop = limit
        self._time_stop_used = time_stop
        gaps = sorted(self._gap_history[-9:])
        opponent_time = gaps[len(gaps) // 2] if gaps else None
        # Require three samples and a recent median under one second.
        trap_ok = self.trap_fast <= 0 or (len(gaps) >= 3 and opponent_time < self.trap_fast)
        code, info = engine["search_root"](our_small, our_medium, our_large, their_small, their_medium,
                                           their_large, ply, start_time, time_stop, time_new_iter,
                                           self.node_limit, self.max_depth,
                                           -contempt if player == 1 else contempt, self.fault_raise_at,
                                           self.fault_exception, trap_ok)
        info["opp_t"] = opponent_time
        info["trap_ok"] = trap_ok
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
        not_losing = []
        for move in moves:
            board_after, reserves_after = copy_state(board, reserves)
            execute_move(board_after, reserves_after, player, move)
            winner = check_winner(board_after, player)
            if winner == player:
                return move
            if winner != opponent:
                not_losing.append((move, board_after, reserves_after))
        for move, board_after, reserves_after in not_losing:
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

    # The garbage collector is off during a step. Reference: https://docs.python.org/3.11/library/gc.html
    def step(self, board, reserves, player, opponent):
        """Choose a move and use a fallback after an engine failure."""
        start_time = _clock()
        self._last_gap = None if self._last_return is None else start_time - self._last_return
        self._turns += 1
        gc.disable()
        self._time_stop_used = None
        move = None
        first_move = None
        try:
            try:
                if not constants.ALLOW_MOVES or constants.WIN_LENGTH != 4:
                    move = self._other_rules_step(board, reserves, player, start_time)
                else:
                    first_move = get_valid_moves(board, reserves, player)[0]
                    move = self._choose_move(board, reserves, player, start_time)
            except (MemoryError, SystemError):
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
            time_stop_used = self._time_stop_used
            if time_stop_used is not None:
                overrun = _clock() - start_time - time_stop_used
                decayed = self._overrun * 0.97
                self._overrun = overrun if overrun > decayed else decayed
            gc.enable()
            self._last_return = _clock()
        return move
