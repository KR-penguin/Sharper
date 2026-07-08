import random

import pytest

from poker.cards import parse_card, new_deck
from poker.engine import PokerEngine
from poker import cheats


def _deck():
    return new_deck(random.Random(42))


@pytest.mark.parametrize("num_players", [2, 3, 4, 5, 6])
def test_stacking_delivers_desired_hole_to_every_seat(num_players):
    want = [parse_card("As"), parse_card("Ah")]
    in_hand = [True] * num_players
    for seat in range(num_players):
        rigged = cheats.arrange_deck_for_seat(_deck(), in_hand, seat, want)
        assert sorted(rigged) == list(range(52))
        eng = PokerEngine(num_players, 200, 1, 2)
        eng.reset_hand(button=0, stacks=[200] * num_players, deck=rigged)
        assert sorted(eng.hole[seat]) == sorted(want)


def test_arrange_rejects_duplicate_cards():
    with pytest.raises(ValueError):
        cheats.arrange_deck_for_seat(_deck(), [True] * 6, 0,
                                     [parse_card("As"), parse_card("As")])


def test_false_shuffle_preserves_on_success_randomizes_on_failure():
    deck = _deck()
    kept, ok = cheats.false_shuffle(deck, random.Random(0), skill=1.0)
    assert ok and kept == list(deck)
    shuffled, ok = cheats.false_shuffle(deck, random.Random(0), skill=0.0)
    assert not ok and sorted(shuffled) == list(range(52))


def test_false_cut_preserves_on_success():
    deck = _deck()
    kept, ok = cheats.false_cut(deck, random.Random(0), skill=1.0)
    assert ok and kept == list(deck)


def test_rig_deck_always_keeps_integrity():
    for t in range(300):
        sess = cheats.TazzaSession(0, random.Random(t))
        sess.new_hand()
        deck, _report, held = sess.rig_deck(
            _deck(), [True] * 6, [parse_card("As"), parse_card("Ah")])
        assert sorted(deck) == list(range(52))
        if held:
            eng = PokerEngine(6, 200, 1, 2)
            eng.reset_hand(button=0, stacks=[200] * 6, deck=deck)
            assert sorted(eng.hole[0]) == sorted([parse_card("As"), parse_card("Ah")])


def test_stash_and_swap_keeps_card_integrity():
    sess = cheats.TazzaSession(0, random.Random(1))
    sess.new_hand()
    eng = PokerEngine(6, 200, 1, 2, rng=random.Random(5))
    eng.reset_hand(button=0)
    stashed = sess.stash_from_deck(eng)
    assert stashed is not None
    swapped = sess.swap_in_stashed(eng, 0)
    assert swapped == stashed
    all_cards = [c for h in eng.hole for c in h] + eng.board
    assert len(all_cards) == len(set(all_cards))
    assert eng.hole[0][0] == stashed


def test_suspicion_stays_within_bounds():
    m = cheats.SuspicionMeter()
    m.add(1000)
    assert m.level == 100.0
    m.cool(1000)
    assert m.level == 0.0


def test_detection_impossible_below_threshold():
    m = cheats.SuspicionMeter()
    m.level = m.THRESHOLD - 1
    assert m.roll_detection(random.Random(0)) is False


def test_clean_play_cools_the_table():
    sess = cheats.TazzaSession(0, random.Random(0))
    sess.susp.level = 40
    sess.new_hand()  # no cheating this hand
    sess.settle_hand(won_amount=-10, big_blind=2, contested=True)
    assert sess.susp.level < 40
