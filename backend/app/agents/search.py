"""Training-free simultaneous-turn search. No hidden reservations are observed.

Iterative deepening publishes only complete root matrices. Interior nodes use
restricted move sets, retaining every immediate scoring/blocking square. Matrix
values use fictitious play (an approximate zero-sum mixed strategy), rather than
assuming the opponent gets to observe our choice. Equal-square contests use the known reservation order when supplied, otherwise
average both orders, with a deterministic tactical retry for the loser.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import random
import time

from ..game import GameState, Mark, WINDOW_DEFS

FULL = (1 << 64) - 1
# mask, adjacent endpoints, points
LINES = []
BY_MOVE = [[] for _ in range(64)]
for length, definitions in WINDOW_DEFS.items():
    for cells, before, after in definitions:
        mask = sum(1 << (r * 8 + c) for r, c in cells)
        ends = sum(1 << (p[0] * 8 + p[1]) for p in (before, after) if p is not None)
        points = {3: 1, 4: 4, 5: 9}[length]
        LINES.append((mask, ends, points, length))
        for r, c in cells:
            BY_MOVE[r * 8 + c].append((mask, ends, points))


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def occupancy(queue):
    return sum(1 << a for a in queue)


@lru_cache(maxsize=50000)
def placed(queue, action):
    """Return FIFO queue and exact score for the new piece only."""
    result = (queue + (action,))[-5:]
    mask = occupancy(result)
    score = sum(p for line, ends, p in BY_MOVE[action]
                if mask & line == line and not mask & ends)
    return result, score


@dataclass(frozen=True)
class Position:
    ours: tuple[int, ...]
    theirs: tuple[int, ...]
    score: int
    opp_score: int

    @classmethod
    def from_state(cls, state: GameState, mark: Mark):
        opponent = Mark.X if mark == Mark.O else Mark.O
        return cls(tuple(p.row * 8 + p.col for p in state.pieces[mark]),
                   tuple(p.row * 8 + p.col for p in state.pieces[opponent]),
                   state.scores[mark], state.scores[opponent])

    def legal(self):
        return tuple(bits(FULL ^ (occupancy(self.ours) | occupancy(self.theirs))))

    def joint(self, ours, theirs):
        if ours == theirs or ours not in self.legal() or theirs not in self.legal():
            raise ValueError('Joint moves must be distinct and currently empty')
        q, s = placed(self.ours, ours)
        o, t = placed(self.theirs, theirs)
        return Position(q, o, self.score + s, self.opp_score + t)

    def terminal_value(self):
        if max(self.score, self.opp_score) < 50:
            return None
        return 10000.0 if self.score > self.opp_score else (-10000.0 if self.score < self.opp_score else 0.0)


@lru_cache(maxsize=8192)
def potential_options(queue):
    """Rank line prospects once per FIFO queue, independent of its opponent."""
    horizons = []
    for horizon in (1, 2, 3):
        own = occupancy(queue[max(0, len(queue) + horizon - 5):])
        options = []
        for mask, ends, points, length in LINES:
            count = (mask & own).bit_count()
            missing = length - count
            if count and missing <= horizon and not own & ends:
                options.append((mask, points * (0.56 ** missing) * (0.78 ** (horizon - 1))))
        options.sort(key=lambda item: -item[1])
        horizons.append(tuple(options))
    return tuple(horizons)


@lru_cache(maxsize=50000)
def potential(queue, opponent):
    """Age-aware prospects, with the same FIFO expiration as line scoring."""
    best = []
    for horizon, options in enumerate(potential_options(queue), 1):
        other = occupancy(opponent[max(0, len(opponent) + horizon - 5):])
        best.append(next((value for mask, value in options if not mask & other), 0.0))
    return sum(best)


def side_value(queue, opponent, legal):
    scoring = sorted((placed(queue, a)[1] for a in legal), reverse=True)
    # Multiple scoring squares are harder to deny than a single extension.
    threats = sum(s * w for s, w in zip(scoring, (0.7, 0.35, 0.12)))
    return threats + 1.3 * potential(queue, opponent)


def evaluate(pos, own_score_weight=1.0):
    terminal = pos.terminal_value()
    if terminal is not None:
        return terminal
    legal = pos.legal()
    return (own_score_weight * (pos.score + side_value(pos.ours, pos.theirs, legal))
            - pos.opp_score - side_value(pos.theirs, pos.ours, legal))


def rank_moves(pos, ours=True, own_score_weight=1.0):
    q, o = (pos.ours, pos.theirs) if ours else (pos.theirs, pos.ours)
    total, opp_total = (pos.score, pos.opp_score) if ours else (pos.opp_score, pos.score)
    ranked = []
    critical = set()
    defenses = []
    opponent_potential = potential(o, q)
    for action in pos.legal():
        new_q, gain = placed(q, action)
        _, deny = placed(o, action)
        if gain or deny:
            critical.add(action)
        # Potential after replacement, not the geometry of pieces about to fade.
        center = (3.5 - abs(action // 8 - 3.5)) + (3.5 - abs(action % 8 - 3.5))
        # Value disrupting the opponent's developing lines as well as building
        # our own. Replacing an old blocker can also expose a threat.
        defense = opponent_potential - potential(o, new_q)
        defenses.append((defense, action))
        value = (own_score_weight * (gain + 1.3 * potential(new_q, o))
                 + deny + 1.3 * defense + 0.008 * center)
        if total + gain >= 50:
            value += 10000
        if opp_total + deny >= 50:
            value += 5000
        ranked.append((action, value))
    # Keep a small number of quiet defensive moves in every search beam.
    defenses.sort(key=lambda item: (-item[0], item[1]))
    critical.update(action for reduction, action in defenses[:2] if reduction > 1e-9)
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked, critical


def solve_matrix(matrix, iterations=96):
    """Fictitious-play average strategies and expected value (zero-sum)."""
    rows, cols = len(matrix), len(matrix[0])
    row_counts, col_counts = [1] * rows, [1] * cols
    row_pay = [sum(row) for row in matrix]
    col_pay = [sum(matrix[i][j] for i in range(rows)) for j in range(cols)]
    for _ in range(iterations):
        best_row = max(row_pay)
        best_col = min(col_pay)
        i = min((k for k in range(rows) if math.isclose(row_pay[k], best_row, rel_tol=1e-12, abs_tol=1e-9)),
                key=lambda k: row_counts[k])
        j = min((k for k in range(cols) if math.isclose(col_pay[k], best_col, rel_tol=1e-12, abs_tol=1e-9)),
                key=lambda k: col_counts[k])
        row_counts[i] += 1
        col_counts[j] += 1
        for r in range(rows):
            row_pay[r] += matrix[r][j]
        for c in range(cols):
            col_pay[c] += matrix[i][c]
    rp = [n / sum(row_counts) for n in row_counts]
    cp = [n / sum(col_counts) for n in col_counts]
    value = sum(rp[i] * cp[j] * matrix[i][j] for i in range(rows) for j in range(cols))
    return rp, value


class SearchTimeout(Exception):
    pass


class SearchEngine:
    def __init__(self, time_limit=0.5, max_depth=5, width=4, seed=0, own_score_weight=1.0, reservation_first=None):
        if time_limit <= 0 or max_depth < 1 or width < 2:
            raise ValueError('Positive time/depth and width >= 2 required')
        if not math.isfinite(own_score_weight) or own_score_weight <= 0:
            raise ValueError('Positive finite scoring weight required')
        self.reservation_first = reservation_first
        self.own_score_weight = own_score_weight
        self.time_limit, self.max_depth, self.width = time_limit, max_depth, width
        self.rng = random.Random(seed)
        self.last_stats = {}

    def check_time(self):
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout()

    def candidates(self, pos, ours, width):
        self.check_time()
        ranked, critical = rank_moves(pos, ours, self.own_score_weight if ours else 1.0)
        # Tactical squares are never removed by the positional beam limit.
        selected = [a for a, _ in ranked if a in critical or a in {v[0] for v in ranked[:width]}]
        return selected

    def value(self, pos, depth):
        self.check_time()
        self.nodes += 1
        terminal = pos.terminal_value()
        if terminal is not None:
            return terminal
        if depth == 0:
            return evaluate(pos, self.own_score_weight)
        key = (pos, depth)
        if key in self.cache:
            return self.cache[key]
        moves = self.candidates(pos, True, self.width)
        replies = self.candidates(pos, False, self.width)
        matrix = self.matrix(pos, moves, replies, depth)
        _, result = solve_matrix(matrix, 48)
        self.cache[key] = result
        return result

    def matrix(self, pos, moves, replies, depth):
        # Demo has a known first reserver; other modes can average both orders.
        # The loser retries using move ordering, without seeing the hidden move.
        retry_ours = next(a for a in moves if a != replies[0]) if len(moves) > 1 else None
        result = []
        for a in moves:
            row = []
            for b in replies:
                self.check_time()
                if a != b:
                    v = self.value(pos.joint(a, b), depth - 1)
                else:
                    alt_a = next((x for x in moves if x != a), retry_ours)
                    alt_b = next((x for x in replies if x != b), None)
                    if alt_a is None or alt_b is None:
                        alternatives = [x for x in pos.legal() if x != a]
                        alt_a = alt_a if alt_a is not None else alternatives[0]
                        alt_b = alt_b if alt_b is not None else alternatives[0]
                    if self.reservation_first is True:
                        v = self.value(pos.joint(a, alt_b), depth - 1)
                    elif self.reservation_first is False:
                        v = self.value(pos.joint(alt_a, b), depth - 1)
                    else:
                        v = (self.value(pos.joint(a, alt_b), depth - 1)
                             + self.value(pos.joint(alt_a, b), depth - 1)) / 2
                row.append(v)
            result.append(row)
        return result

    def choose(self, state, mark):
        start = time.perf_counter()
        self.deadline = start + self.time_limit
        self.nodes, self.cache = 0, {}
        pos = Position.from_state(state, mark)
        if state.pending[mark] is not None or pos.terminal_value() is not None:
            raise ValueError('No move available')
        # Hidden pending coordinate is never used as an opponent response.
        # It is excluded only because the reservation protocol forbids it.
        reserved = {r * 8 + c for r, c in state.reserved_squares()}
        ranked, _ = rank_moves(pos, own_score_weight=self.own_score_weight)
        ranked = [(a, v) for a, v in ranked if a not in reserved]
        if not ranked:
            raise ValueError('No legal move')
        best = ranked[0][0]
        scores = dict(ranked)
        completed = 0
        try:
            # All legal root moves are checked at depth one. Subsequent depths
            # use a beam, always supplemented with every scoring/blocking move.
            for depth in range(1, self.max_depth + 1):
                self.check_time()
                moves = ([a for a, _ in ranked] if depth == 1 else
                         [a for a in self.candidates(pos, True, max(8, self.width)) if a not in reserved])
                replies = self.candidates(pos, False, max(6, self.width))
                matrix = self.matrix(pos, moves, replies, depth)
                probs, _ = solve_matrix(matrix)
                # Remove the fictitious-play initialization mass before sampling
                # so dominated moves do not receive deliberate exploration.
                mass = [max(0.0, p * (96 + len(moves)) - 1) for p in probs]
                best = self.rng.choices(moves, weights=mass, k=1)[0]
                scores = {a: min(row) for a, row in zip(moves, matrix)}
                completed = depth
        except SearchTimeout:
            pass
        self.last_stats = {'depth': completed, 'nodes': self.nodes,
                           'elapsed_sec': time.perf_counter() - start,
                           'cache_entries': len(self.cache)}
        return divmod(best, 8), scores
