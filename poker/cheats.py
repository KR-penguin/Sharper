"""Tazza-style cheat mechanics — a movie-inspired game feature.

Every technique here manipulates only the in-memory virtual deck (a list of ints
0..51). It confers no real-world card-handling skill and is purely for the game's
drama, in the spirit of the film 타짜. The real point of the film is not the moves
but the risk of getting caught, so each technique feeds a suspicion meter.

Techniques:
    arrange_deck_for_seat : stack a desired hole to a specific seat
    false_shuffle         : keep the stacked order while appearing to shuffle
    false_cut             : keep the stacked order while appearing to cut
    TazzaSession.stash/swap : palm a card and swap it into hand later

User-facing strings are intentionally Korean (game content); code is English.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

DECK_SIZE = 52


def dealing_position(in_hand: Sequence[bool], seat: int) -> int:
    """Number of dealt-in players seated before `seat`. The engine deals two
    cards per dealt-in player in seat order, popping from the end of the deck."""
    return sum(1 for i in range(seat) if in_hand[i])


def arrange_deck_for_seat(base_deck: Sequence[int], in_hand: Sequence[bool],
                          seat: int, desired_hole: Sequence[int]) -> List[int]:
    """Return a 52-card permutation so the engine deals `desired_hole` to `seat`.

    The engine uses deck.pop(): the j-th dealt card sits at absolute index 51-j,
    and the player at dealing position `pos` receives dealt cards 2*pos and 2*pos+1.
    """
    if len(desired_hole) != 2 or desired_hole[0] == desired_hole[1]:
        raise ValueError("desired_hole must be two distinct cards")
    pos = dealing_position(in_hand, seat)
    slots: List[Optional[int]] = [None] * DECK_SIZE
    slots[DECK_SIZE - 1 - (2 * pos)] = desired_hole[0]
    slots[DECK_SIZE - 1 - (2 * pos + 1)] = desired_hole[1]
    used = set(desired_hole)
    remaining = [c for c in base_deck if c not in used]
    ri = 0
    for k in range(DECK_SIZE):
        if slots[k] is None:
            slots[k] = remaining[ri]
            ri += 1
    assert sorted(slots) == list(range(52)), "rigged deck lost its integrity"
    return slots  # type: ignore[return-value]


def next_board_cards(deck: Sequence[int], k: int) -> List[int]:
    """The next `k` community cards that will come off `deck` (a peek)."""
    return [deck[-1 - i] for i in range(min(k, len(deck)))]


def false_shuffle(deck: Sequence[int], rng: random.Random, skill: float = 0.72):
    """Pretend to shuffle. On a passed skill roll the order is preserved; on a
    failed roll the shuffle 'slips' and truly randomizes. Returns (deck, success)."""
    if rng.random() < skill:
        return list(deck), True
    d = list(deck)
    rng.shuffle(d)
    return d, False


def false_cut(deck: Sequence[int], rng: random.Random, skill: float = 0.78):
    """Pretend to cut. Success preserves order; failure performs a real cut that
    shifts the stack out of place. Returns (deck, success)."""
    if rng.random() < skill:
        return list(deck), True
    d = list(deck)
    cut = rng.randrange(10, 42)
    return d[cut:] + d[:cut], False


def famous_setups() -> List[tuple]:
    """Cooler starting hands offered to the player: (label, two-card codes)."""
    return [
        ("포켓 에이스 (AA)", ("As", "Ah")),
        ("포켓 킹 (KK)", ("Ks", "Kh")),
        ("에이스킹 수딧 (AKs)", ("As", "Ks")),
        ("포켓 퀸 (QQ)", ("Qs", "Qh")),
    ]


@dataclass
class SuspicionMeter:
    """The heat gauge. 0 is perfectly clean, 100 flips the table."""
    level: float = 0.0
    uses: int = 0
    caught: bool = False
    history: List[str] = field(default_factory=list)

    THRESHOLD: float = 72.0

    def add(self, amount: float, why: str = "") -> None:
        self.level = max(0.0, min(100.0, self.level + amount))
        if amount != 0 and why:
            sign = "+" if amount >= 0 else ""
            self.history.append(f"{why} ({sign}{amount:.0f})")

    def cool(self, amount: float, why: str = "") -> None:
        self.add(-abs(amount), why)

    def roll_detection(self, rng: random.Random) -> bool:
        """Above the threshold, catch probability grows with how far over you are."""
        if self.level < self.THRESHOLD:
            return False
        over = (self.level - self.THRESHOLD) / (100.0 - self.THRESHOLD)
        p = min(0.95, 0.25 + 0.7 * over)
        if rng.random() < p:
            self.caught = True
            return True
        return False


class TazzaSession:
    """Cheat state for one human seat across a session, plus the consequences
    (suspicion updates, stash bookkeeping, detection rolls)."""

    def __init__(self, seat: int, rng: Optional[random.Random] = None):
        self.seat = seat
        self.rng = rng or random.Random()
        self.susp = SuspicionMeter()
        self.stashed_card: Optional[int] = None
        self.cheated_this_hand = False
        self.rigged_hole: Optional[tuple] = None

    def new_hand(self) -> None:
        self.stashed_card = None
        self.cheated_this_hand = False
        self.rigged_hole = None

    def rig_deck(self, base_deck: Sequence[int], in_hand: Sequence[bool],
                 desired_hole: Sequence[int], do_false_shuffle: bool = True,
                 do_false_cut: bool = True, shuffle_skill: float = 0.72,
                 cut_skill: float = 0.78):
        """Stack `desired_hole` for this seat, optionally covered by a false
        shuffle/cut. `shuffle_skill`/`cut_skill` set the technique success rates
        (a persona's hands). Returns (final_deck, report, stack_held).

        A failed skill roll can destroy the stack (the deal comes out honest) and
        spikes suspicion — the same as blowing the move at the table."""
        deck = arrange_deck_for_seat(base_deck, in_hand, self.seat, desired_hole)
        report: List[str] = []
        heat = 30.0
        stack_held = True

        if do_false_shuffle:
            deck, ok = false_shuffle(deck, self.rng, skill=shuffle_skill)
            if ok:
                heat -= 12
                report.append("이리야 성공 — 섞는 척하며 밑장을 지켰다")
            else:
                heat += 12
                stack_held = False
                report.append("이리야 실패! 손이 엉켜 패가 흩어졌다")
        if do_false_cut and stack_held:
            deck, ok = false_cut(deck, self.rng, skill=cut_skill)
            if ok:
                heat -= 8
                report.append("목치기 성공 — 떼는 척 원위치")
            else:
                heat += 10
                stack_held = False
                report.append("목치기 실패! 컷이 진짜로 먹었다")

        if not stack_held:
            deck, _ = false_shuffle(deck, random.Random(), skill=0.0)
        else:
            self.rigged_hole = tuple(desired_hole)

        self.susp.add(max(6.0, heat), "스테킹")
        self.cheated_this_hand = True
        report.append(f"의심도 {self.susp.level:.0f}/100")
        return deck, " · ".join(report), stack_held

    def stash_from_deck(self, eng) -> Optional[int]:
        """Stash step 1: palm the top card off the deck (remove it from play)."""
        if self.stashed_card is not None:
            return None
        if len(eng.deck) <= 6:
            return None
        self.stashed_card = eng.deck.pop()
        self.susp.add(14.0, "스태시(팜)")
        self.cheated_this_hand = True
        return self.stashed_card

    def can_swap(self) -> bool:
        return self.stashed_card is not None

    def swap_in_stashed(self, eng, hole_index: int) -> Optional[int]:
        """Stash step 2: swap the palmed card into hand; the replaced card is
        palmed away. Returns the swapped-in card, or None if not possible."""
        if self.stashed_card is None:
            return None
        in_play = set(eng.board)
        for h in eng.hole:
            in_play.update(h)
        if self.stashed_card in in_play:
            return None
        eng.hole[self.seat][hole_index] = self.stashed_card
        swapped = self.stashed_card
        self.stashed_card = None
        self.susp.add(26.0, "패 스왑")
        self.cheated_this_hand = True
        return swapped

    def settle_hand(self, won_amount: int, big_blind: int, contested: bool) -> Optional[str]:
        """Update heat after a hand and roll for detection. Returns a dramatic
        message on getting caught, else None."""
        if self.cheated_this_hand:
            if won_amount > 0 and contested:
                bb = won_amount / big_blind
                self.susp.add(min(40.0, 6.0 + bb * 0.8), f"큰 판을 먹음(+{bb:.0f}bb)")
            if self.susp.roll_detection(self.rng):
                return self._caught_message()
        else:
            self.susp.cool(9.0, "클린 플레이")
            if won_amount < 0:
                self.susp.cool(5.0, "얌전히 잃어줌")
        return None

    def _caught_message(self) -> str:
        return (
            "\n" + "━" * 58 + "\n"
            "  ⚠  들켰다.\n"
            "  \"손모가지 걸고 하는 거니까.\"\n"
            "  누군가 당신의 손목을 낚아챈다. 밑장이 드러났다.\n"
            + "━" * 58
        )
