"""Poker hand evaluation.

`evaluate5` scores a 5-card hand as a single integer where a larger number is a
stronger hand.  `evaluate7` returns the best 5-card score out of 7 cards by brute
force over all C(7,5)=21 combinations.  Brute force is chosen deliberately: it is
easy to verify as correct, and 21 combinations is cheap at the scale we run.

Score layout (base-16 so ranks 0..12 fit in one nibble):

    score = category * 16**5 + t0 * 16**4 + t1 * 16**3 + ... + t4

where `category` is 0..8 and t0..t4 are tie-break ranks ordered from most to
least significant, padded with zeros.  Because every hand uses the same 5 nibble
slots, integer comparison of scores yields the correct ordering.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Sequence

# Hand categories, weakest to strongest.
HIGH_CARD = 0
PAIR = 1
TWO_PAIR = 2
TRIPS = 3
STRAIGHT = 4
FLUSH = 5
FULL_HOUSE = 6
QUADS = 7
STRAIGHT_FLUSH = 8

CATEGORY_NAMES = {
    HIGH_CARD: "High Card",
    PAIR: "Pair",
    TWO_PAIR: "Two Pair",
    TRIPS: "Three of a Kind",
    STRAIGHT: "Straight",
    FLUSH: "Flush",
    FULL_HOUSE: "Full House",
    QUADS: "Four of a Kind",
    STRAIGHT_FLUSH: "Straight Flush",
}

_BASE = 16


def _pack(category: int, tiebreak: Sequence[int]) -> int:
    """Pack a category and up to 5 tie-break ranks into a comparable integer."""
    score = category
    padded = list(tiebreak) + [0] * (5 - len(tiebreak))
    for t in padded:
        score = score * _BASE + t
    return score


def _straight_high(ranks_present: Sequence[int]) -> int | None:
    """Given the set of distinct ranks present (0..12), return the high card of
    the best straight, or None. Handles the wheel (A-2-3-4-5) where Ace is low."""
    present = set(ranks_present)
    # Ace (rank 12) also plays as the low card below Two (rank -1) for the wheel.
    if 12 in present:
        present = present | {-1}
    high = None
    for top in range(12, 2, -1):  # a straight's high card ranges from 5(idx3)..A(12)
        if all((top - i) in present for i in range(5)):
            high = top
            break
    return high


def evaluate5(cards: Sequence[int]) -> int:
    """Score exactly 5 cards. Larger is better."""
    ranks = [c // 4 for c in cards]
    suits = [c % 4 for c in cards]

    cnt = Counter(ranks)
    # Ranks ordered by (count desc, rank desc): the natural tie-break order for
    # pairs/trips/quads/full-houses.
    ordered = sorted(cnt.keys(), key=lambda r: (cnt[r], r), reverse=True)
    counts = [cnt[r] for r in ordered]

    is_flush = len(set(suits)) == 1
    sh = _straight_high(ranks)
    is_straight = sh is not None

    if is_straight and is_flush:
        return _pack(STRAIGHT_FLUSH, [sh])
    if counts[0] == 4:
        return _pack(QUADS, ordered)            # [quad rank, kicker]
    if counts[0] == 3 and len(counts) > 1 and counts[1] == 2:
        return _pack(FULL_HOUSE, ordered)       # [trip rank, pair rank]
    if is_flush:
        return _pack(FLUSH, sorted(ranks, reverse=True))
    if is_straight:
        return _pack(STRAIGHT, [sh])
    if counts[0] == 3:
        return _pack(TRIPS, ordered)            # [trip, kicker, kicker]
    if counts[0] == 2 and len(counts) > 1 and counts[1] == 2:
        return _pack(TWO_PAIR, ordered)         # [hi pair, lo pair, kicker]
    if counts[0] == 2:
        return _pack(PAIR, ordered)             # [pair, k, k, k]
    return _pack(HIGH_CARD, sorted(ranks, reverse=True))


def evaluate7(cards: Sequence[int]) -> int:
    """Best 5-card score out of 5, 6, or 7 cards."""
    n = len(cards)
    if n == 5:
        return evaluate5(cards)
    if n < 5:
        raise ValueError("need at least 5 cards to evaluate")
    best = -1
    for combo in combinations(cards, 5):
        s = evaluate5(combo)
        if s > best:
            best = s
    return best


def hand_category(score: int) -> int:
    """Extract the category (0..8) from a packed score."""
    return score // (_BASE ** 5)


def hand_category_name(score: int) -> str:
    return CATEGORY_NAMES[hand_category(score)]
