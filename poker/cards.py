"""Card encoding and helpers.

A card is an integer 0..51.
    rank = card // 4   (0 = Two, 1 = Three, ..., 8 = Ten, 9 = Jack, 10 = Queen,
                        11 = King, 12 = Ace)
    suit = card % 4    (0 = clubs, 1 = diamonds, 2 = hearts, 3 = spades)
So card 0 = 2c and card 51 = As.
"""
from __future__ import annotations

import random
from typing import List, Sequence

RANKS = "23456789TJQKA"          # index == rank value (0..12)
SUITS = "cdhs"                   # clubs, diamonds, hearts, spades
SUIT_SYMBOLS = {0: "♣", 1: "♦", 2: "♥", 3: "♠"}  # ♣ ♦ ♥ ♠


def make_card(rank: int, suit: int) -> int:
    """Build a card id from a rank (0..12) and suit (0..3)."""
    return rank * 4 + suit


def card_rank(card: int) -> int:
    return card // 4


def card_suit(card: int) -> int:
    return card % 4


def card_str(card: int) -> str:
    """Plain two-character representation, e.g. 'As', 'Td', '2c'."""
    return RANKS[card // 4] + SUITS[card % 4]


def card_pretty(card: int) -> str:
    """Rank + suit symbol, e.g. 'A♠'."""
    return RANKS[card // 4] + SUIT_SYMBOLS[card % 4]


def cards_str(cards: Sequence[int]) -> str:
    return " ".join(card_str(c) for c in cards)


def parse_card(text: str) -> int:
    """Parse 'As', 'td', '2C' -> card id. Raises ValueError on bad input."""
    text = text.strip()
    if len(text) != 2:
        raise ValueError(f"bad card {text!r}")
    r = RANKS.index(text[0].upper())
    s = SUITS.index(text[1].lower())
    return make_card(r, s)


def new_deck(rng: random.Random | None = None) -> List[int]:
    """Return a freshly shuffled 52-card deck."""
    deck = list(range(52))
    (rng or random).shuffle(deck)
    return deck
