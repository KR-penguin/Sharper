from poker.cards import parse_card
from poker.evaluator import (
    evaluate5, evaluate7, hand_category_name,
    HIGH_CARD, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS,
    STRAIGHT_FLUSH, hand_category,
)


def h(*codes):
    return [parse_card(c) for c in codes]


def test_category_ordering_is_strictly_increasing():
    chain = [
        h("7c", "5d", "3h", "2s", "9c"),   # high card
        h("2c", "2d", "7h", "5s", "9c"),   # pair
        h("Kc", "Kd", "7h", "7s", "9c"),   # two pair
        h("Kc", "Kd", "Kh", "7s", "9c"),   # trips
        h("Ac", "2d", "3h", "4s", "5c"),   # wheel straight
        h("2c", "3d", "4h", "5s", "6c"),   # 6-high straight
        h("2c", "5c", "8c", "Jc", "Kc"),   # flush
        h("Kc", "Kd", "Kh", "7s", "7c"),   # full house
        h("Kc", "Kd", "Kh", "Ks", "7c"),   # quads
        h("2c", "3c", "4c", "5c", "6c"),   # straight flush
    ]
    scores = [evaluate5(c) for c in chain]
    assert scores == sorted(scores)
    assert len(set(scores)) == len(scores)


def test_expected_categories():
    assert hand_category(evaluate5(h("Tc", "Jc", "Qc", "Kc", "Ac"))) == STRAIGHT_FLUSH
    assert hand_category(evaluate5(h("Ac", "2d", "3h", "4s", "5c"))) == STRAIGHT
    assert hand_category(evaluate5(h("9c", "9d", "9h", "9s", "2c"))) == QUADS
    assert hand_category(evaluate5(h("Ac", "Ad", "Ah", "Ks", "Kc"))) == FULL_HOUSE


def test_wheel_is_five_high_and_loses_to_six_high():
    wheel = evaluate5(h("Ac", "2d", "3h", "4s", "5c"))
    six_high = evaluate5(h("2c", "3d", "4h", "5s", "6c"))
    assert six_high > wheel


def test_kickers_matter():
    # Both a pair of aces; the second has the better kicker.
    weak = evaluate5(h("Ac", "Ad", "5h", "3s", "2c"))
    strong = evaluate5(h("Ah", "As", "Kh", "3d", "2d"))
    assert strong > weak


def test_two_pair_tiebreak_by_higher_pair_then_kicker():
    a = evaluate5(h("Ac", "Ad", "2h", "2s", "Kc"))  # aces up, K kicker
    b = evaluate5(h("Ac", "Ad", "2h", "2s", "Qc"))  # aces up, Q kicker
    c = evaluate5(h("Kc", "Kd", "Qh", "Qs", "Ac"))  # kings up
    assert a > b > c


def test_seven_card_picks_best_five():
    # Board is a made flush; the two hole cards add nothing better.
    cards = h("2c", "5c", "8c", "Jc", "Kc", "9d", "3s")
    assert hand_category_name(evaluate7(cards)) == "Flush"


def test_seven_card_wheel_detected():
    cards = h("Ac", "2d", "3h", "4s", "5c", "Kd", "Kh")
    assert hand_category_name(evaluate7(cards)) == "Straight"


def test_identical_hands_tie():
    a = evaluate7(h("As", "Ks", "Qh", "Jd", "Tc", "2c", "3d"))
    b = evaluate7(h("Ah", "Kh", "Qs", "Jc", "Td", "2h", "3s"))
    assert a == b  # both Broadway straight, equal rank
