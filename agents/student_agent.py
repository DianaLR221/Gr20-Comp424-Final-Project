"""v0"""
from agents.agent import Agent
from store import register_agent
from helpers import Move, LINES
from constants import *
import numpy as np
import time

class _Tables:
    """Build board and move lookup tables."""
    # Reference: https://github.com/official-stockfish/Stockfish/blob/master/src/bitboard.h
    # Reference: https://github.com/official-stockfish/Stockfish/blob/master/src/types.h

    def __init__(self):
        # Board configurations and occupation for the 16-cell board
        # 2^16 = 65536 masks
        boardConfigs = np.arange(65536, dtype=np.int64)
        occupCount = np.zeros(65536, dtype=np.int64)
        # Similar popcount code at
        # https://learning.oreilly.com/library/view/beautiful-code/9780596510046/ch10.html#divide_and_conquer
        for i in range(16):
            occupCount += (boardConfigs & 1)
            boardConfigs = boardConfigs >> 1
        boardConfigs = np.arange(65536, dtype=np.int64)
        antiConfigs = (65535 ^ boardConfigs)
        self.np_bc = occupCount
        self.BC = occupCount.tolist()
        self.NOT = antiConfigs.tolist()
        self.np_masks = boardConfigs

        # Each board configuration mask and its occupied cells
        cellConfig = [()] * 65536
        for mask in range(1, 65536):
            ls1b = mask & -mask
            # the lowest set bit plus the entry without it.
            cellConfig[mask] = (ls1b,) + cellConfig[mask ^ ls1b]
        self.BITS = cellConfig

        # Masks for the 10 winning lines
        # The number for a cell is 4 * row + column
        self.line_masks = [sum(1 << (4 * r + c) for r, c in ln) for ln in LINES[4]]

        # Line Set Masks: sets of lines, 2^10 = 1024 sets of lines
        # Cells that are on 1 or 2 lines of some line set
        onLine = [0] * 1024
        on2Lines = [0] * 1024
        for set in range(1,1024):
            # Lowest bit, represents a line
            ls1b = set & -set
            remaining = set ^ ls1b
            # Cells of lowest line
            # The number of a line is 0, 1, ..., 9 = bit_length() - 1
            lowestCells = self.line_masks[ls1b.bit_length() - 1]
            onLine[set] = onLine[remaining] | lowestCells
            # keep the crossings of the remaining line set.
            on2Lines[set] = on2Lines[remaining] | (onLine[remaining] & lowestCells)
        self.LS1 = onLine
        self.LS2 = on2Lines

        # Move Masks:
        # 3 sizes * (16 cells + 1 reserve) sources * 16 destinations = 816 moves
        sizeMask = [0] * 816
        srcMask = [0] * 816
        destMask = [0] * 816
        xMask = [0] * 816

        # Effect of a move on the key of a position
        # For both players
        keyChange = [[0] * 816, [0] * 816]

        # Turn a move into correct format: (src cell, dest cell, size)
        decode = [None] * 816
        for size in range(3):
            #-1 represents the reserves
            for src in range(-1, 16):
                for dest in range(16):
                    # How a move is encoded
                    code = 272 * size + 16 * (src + 1) + dest

                    # Source mask
                    if src < 0: srcCellMask = 0
                    else: srcCellMask = 1 << src
                    # Destination mask
                    destCellMask = 1 << dest
                    # Store masks in respective lists
                    sizeMask[code] = size
                    srcMask[code] = srcCellMask
                    destMask[code] = destCellMask
                    # Take piece off old cell and put it on the new cell
                    xMask[code] = srcCellMask ^ destCellMask

                    # Sizes are stored separately for each player in the key
                    # 3 p1 sizes (3 * 16 bits), then 3 p2 sizes (3 * 16 bits)
                    keyChange[0][code] = (srcCellMask ^ destCellMask) << (16 * size)
                    keyChange[1][code] = (srcCellMask ^ destCellMask) << (16 * (size +3))

                    # Fill the decode table according to established encoding
                    decode[code] = (None if src < 0 else (src // 4, src % 4), (dest // 4, dest % 4), size)
        self.MSZ = sizeMask
        self.MSRC = srcMask
        self.MDST = destMask
        self.MX = xMask
        self.XK = keyChange
        self.DECODE = decode

        # For all possible moves that place a piece on a certain dest cell
        codes = list(range(816))
        def byte_tables(base):
            """Build two 8-bit move lookup tables."""
            # 2^8 = 256
            lo = [()] * 256 #move list to dest cells 0-7
            hi = [()] * 256 #move list to dest cells 8-15

            for m in range(1, 256):
                ls1b = m & -m  # lowest set bit
                # Index of ls1b cell within half-table
                i = ls1b.bit_length() - 1
                lo[m] = (codes[base + i],) + lo[m ^ ls1b]       #base + i for moves to cells 0-7
                hi[m] = (codes[base + i + 8],) + hi[m ^ ls1b]   #add 8 for moves to cells 8-15
            return lo, hi

        # Get half-tables of placing a new piece of specified size
        # Which placement moves are possible for that piece
        self.PLACE = [byte_tables(272 * size) for size in range(3)]
        # Get half-tables of moving a piece from src cell of specified size
        # Which movement moves are possible for that piece
        self.BOARD = [{1 << src: byte_tables(272 * size + 16 * (src + 1)) for src in range(16)}
                      for size in range(3)]

class _LiveTables:
    """Build lookup tables for the obstacle position."""
    # Reference: https://github.com/PascalPons/connect4/blob/master/Position.hpp

    def __init__(self, T, free):
        """Build tables and initialize state."""
        boardConfig = T.np_masks
        occupCount = T.np_bc

        # Shows which cell is required to complete a line of our pieces
        complete = np.zeros(65536, dtype=np.int64)
        # Shows 1 if cells c in win[c] are in a complete line
        win = np.zeros(65536, dtype=np.int64)
        # Shows which live lines have at least a cell from c in touch[c]
        touch = np.zeros(65536, dtype=np.int64)
        # Shows which live lines have 2 cells from c in lHas2[c]
        lHas2 = np.zeros(65536, dtype=np.int64)
        # Shows which live lines have 3 cells from c in lHas3[c]
        lHas3 = np.zeros(65536, dtype=np.int64)
        # Live lines that pass through 1 cell
        live1cell = {1 << i: 0 for i in range(16)}
        # Based on how many live lines pass through the cell
        cellValue = [0] * 16
        # The set of live lines
        live = 0

        # Using the numpy arrays properties, fill in all entries
        # at once
        for index, line in enumerate(T.line_masks):
            # Skip if there is an obstacle on the line
            if line & free != line: continue
            live = live | 1 << index
            # Cells shared between all configurations and this line
            lineIntersect = boardConfig & line
            # How many occupied cells are on this line for each config
            count = occupCount[lineIntersect]
            win = win | (count == 4)
            # Shift by index if condition is true, i.e. 1, to
            # set the bit index for each array
            touch = touch | (count > 0).astype(np.int64) << index
            lHas2 = lHas2 | (count == 2).astype(np.int64) << index
            lHas3 = lHas3 | (count == 3).astype(np.int64) << index
            # When there are 3 cells in the line, which cell is missing
            complete |= np.where(count == 3, line ^ lineIntersect, 0)
            # Determine value
            for i in range(16):
                if line >> i & 1:
                    live1cell[1 << i] = live1cell[1 << i] | 1 << index
                    cellValue[i] += 1

        self.LIVE = live
        self.NLIVE = bin(live).count("1")       #Count how many live lines
        self.COMPLETE = complete.tolist()
        self.WIN = win.tolist()
        self.NOTOUCH = (live ^ touch).tolist()  #Live lines with no cells in n NOTOUCH[n]
        self.TC = occupCount[touch].tolist()    #How many live lines have a cell in n TC[n]
        self.L2 = lHas2.tolist()
        self.L3 = lHas3.tolist()
        self.LOF = live1cell

        # The position value for sets of pieces
        valSum = np.zeros(65536, dtype=np.int64)
        for i in range(16):
            # Sum of cellValue[i] over cells of n in valSum[n]
            valSum += ((boardConfig >> i) & 1) * cellValue[i]
        self.VS = (2 * valSum).tolist()  # small, medium and large pieces weigh 2, 3 and 6
        self.VM = (3 * valSum).tolist()
        self.VL = (6 * valSum).tolist()
        # The free cells outside of a given mask n in FN[n]
        self.FN = (free & (65535 ^ boardConfig)).tolist()

        # Rough scoring that prioritizes larger pieces
        # whose destination is a busy cell
        priority = [0] * 816
        for code in range(816):
            size = T.MSZ[code]
            srcCellMask = T.MSRC[code]
            destCellMask = T.MDST[code]
            priority[code] = (size + 1) * cellValue[destCellMask.bit_length() - 1] * 4 - (8 if srcCellMask else 0)
        self.PRIOR = priority


@register_agent("student_agent")
class StudentAgent(Agent):
    """Negamax alpha-beta with iterative deepening."""

    class SearchTimeout(Exception):
        """The current search ran out of time."""

    def __init__(self):
        """Build tables and initialize state."""
        super().__init__()
        self.name = "StudentAgentV0"
        self._tables = _Tables() # building general lookup tables once
        self._live = None # no obstacle specific tables yet
        self._free = None # haven't recorded usable-square mask yet
        self._turns = 0

    def _encode_state(self, board, reserves):
        """Encode both players in six piece masks and two reserve tuples."""
        planes = [0] * 6
        free = 65535 # initially we mark every square as usable
        # visit each square + calculate its one-square mask
        for row in range(4):
            for col in range(4):
                bit = 1 << (4 * row + col)
                # if blocked square --> toggle out its bit and skip its piece slots
                if board[row, col, 0] == OBSTACLE:
                    free ^= bit
                    continue
                # go through all 3 size slots including covered pieces
                for size in range(3):
                    owner = int(board[row, col, size])
                    # if a piece exist --> mark its square in appropriate owner/size mask
                    if owner:
                        planes[3 * (owner - 1) + size] |= bit
        # convert reserve counts for player 1 and 2 to integers
        counts = (tuple(map(int, reserves[1])), tuple(map(int, reserves[2])))
        return (tuple(planes), counts), free
        # returns (six piece bitboards, both players reserves), usable square mask

    @staticmethod
    def _tops(planes): # starter code bitboard adaptation of top_view()
        """Return the visible pieces from the six masks."""
        large = planes[2] | planes[5]  # both players' large pieces
        medium = planes[1] | planes[4] # combine both players medium pieces
        visible = ( # applies the visibility rule to planes
            planes[0] & ~(large | medium), planes[1] & ~large, planes[2],
            planes[3] & ~(large | medium), planes[4] & ~large, planes[5],
        )
        return visible
    def _moves(self, state, player): # starter code bitboard adaptation of get_valid_moves()
        """Generate legal move codes."""
        planes, reserves = state # get positions
        tops = self._tops(planes) # calculate visible pieces

        # get where any large, medium or other pieces exists
        large = planes[2] | planes[5] # positions of large pieces
        medium = planes[1] | planes[4] # positions of medium pieces
        occupied = large | medium | planes[0] | planes[3] # + positions of small pieces

        # create destination mask for the 3 sizes
        destinations = (
            self._free & ~occupied, # Small pieces: only empty usable squares
            self._free & ~(medium | large), # Medium pieces: empty squares or cover small pieces
            self._free & ~large, # Large pieces: anywhere without another large piece
        )

        moves = [] # create result list
        offset = 3 * (player - 1) # Player 1 = 0, Player 2 = 3

        # go through each size and its legal destination mask
        for size, target in enumerate(destinations):
            # if the player has a reserve piece of this size --> add its placement moves
            if reserves[player - 1][size]:
                lo, hi = self._tables.PLACE[size] # lo = squares 0-7, hi = squares 8-15
                moves.extend(lo[target & 255]) # placement moves to squares 0-7
                moves.extend(hi[target >> 8]) # placement moves to squares 8-15
            # if board moves are allowed --> each visible piece of this size
            if ALLOW_MOVES:
                for source in self._tables.BITS[tops[offset + size]]:
                    target_without_source = target & ~source # the source square is no destination
                    lo, hi = self._tables.BOARD[size][source] # lo: squares 0-7, hi: squares 8-15
                    moves.extend(lo[target_without_source & 255]) # board moves to squares 0-7
                    moves.extend(hi[target_without_source >> 8]) # board moves to squares 8-15
        return moves # return legal move codes


    def _apply(self, state, player, code): # starter code bitboard adaptation of execute_move()
        """Return the state after a move."""
        planes, reserves = state
        planes = list(planes) # create mutable copy of the mask
        size = self._tables.MSZ[code] # get the move piece size (0:small, 1:medium, 2:large)
        planes[3 * (player - 1) + size] ^= self._tables.MX[code] # lift from the source, put on the destination

        # subtract the piece from the player's reserve after placing it on the board
        if self._tables.MSRC[code] == 0:
            counts = list(reserves[player - 1]) # copy player's reserve counts for editing
            counts[size] -= 1 # subtract one piece of the size just placed
            # update reserve structure
            reserves = list(reserves)
            reserves[player - 1] = tuple(counts)
            reserves = tuple(reserves)
        return tuple(planes), reserves

    def _terminal_score(self, state, player, ply): # starter code adaptation of check_endgame()
        """Check completed lines, with uncovering priority, then the ply cap."""
        tops = self._tops(state[0])
        owners = (
            tops[0] | tops[1] | tops[2], # combine player 1's visible pieces
            tops[3] | tops[4] | tops[5], # combine player 2's visible pieces
        )
        if self._live.WIN[owners[player - 1]]: # the player to move has a line
            return 10_000 # next player won
        if self._live.WIN[owners[2 - player]]: # the player who just moved has a line
            return -10_000 # next player lost
        if ply >= MAX_PLIES: # if neither player won --> 0 = draw
            return 0
        return None # no line or draw limit ended the game

    def _evaluate(self, state, player):
        """Score visible pieces on unblocked lines."""
        tops = self._tops(state[0])
        ours = tops[3 * (player - 1)] | tops[3 * (player - 1) + 1] | tops[3 * (player - 1) + 2]
        opponent = 3 - player
        theirs = tops[3 * (opponent - 1)] | tops[3 * (opponent - 1) + 1] | tops[3 * (opponent - 1) + 2]
        score = 0
        weights = (0, 1, 4, 16, 64)
        for line in self._tables.line_masks:
            if line & self._free != line:
                continue
            if line & theirs == 0:
                score += weights[self._tables.BC[line & ours]]
            if line & ours == 0:
                score -= weights[self._tables.BC[line & theirs]]
        return score

    def step(self, board, reserves, player, opponent):
        """Return the best move from the last completed search depth."""
        deadline = time.perf_counter() + STEP_TIME_LIMIT - 0.2
        if WIN_LENGTH != 4:
            raise ValueError("This agent requires four-in-a-row rules.")
        state, free = self._encode_state(board, reserves)
        if free != self._free:
            self._live = _LiveTables(self._tables, free)
            self._free = free
        ply = 2 * self._turns + player - 1
        self._turns += 1
        moves = self._moves(state, player)
        saved_move = moves[0]
        for depth in range(1, MAX_PLIES - ply + 1):
            try:
                candidate = self._search_root(state, player, ply, depth, moves, deadline)
                self._check_time(deadline)
            except self.SearchTimeout:
                break
            saved_move = candidate
        return Move(*self._tables.DECODE[saved_move])

    def _search_root(self, state, player, ply, depth, moves, deadline):
        """Compare all root moves at one depth."""
        best_move = moves[0]
        best_score = float("-inf")
        for move in moves:
            self._check_time(deadline)
            child = self._apply(state, player, move)
            score = -self._alpha_beta(
                child, 3 - player, ply + 1, depth - 1,
                float("-inf"), -best_score, deadline,
            )
            if score > best_score:
                best_score, best_move = score, move
        return best_move

    def _alpha_beta(self, state, player, ply, depth, alpha, beta, deadline):
        """Search replies with negamax alpha-beta."""
        self._check_time(deadline)
        terminal = self._terminal_score(state, player, ply)
        if terminal is not None:
            return terminal
        moves = self._moves(state, player)
        if not moves:
            return -10_000
        if depth == 0:
            return self._evaluate(state, player)
        best_score = float("-inf")
        for move in moves:
            self._check_time(deadline)
            score = -self._alpha_beta(
                self._apply(state, player, move), 3 - player, ply + 1,
                depth - 1, -beta, -alpha, deadline,
            )
            best_score = max(best_score, score)
            alpha = max(alpha, best_score)
            if alpha >= beta:
                break
        return best_score

    @staticmethod
    def _check_time(deadline):
        """Raise SearchTimeout at the deadline."""
        if time.perf_counter() >= deadline:
            raise StudentAgent.SearchTimeout
