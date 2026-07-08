import random

import pytest

from poker.engine import PokerEngine
from poker import env


@pytest.mark.parametrize("num_players", [2, 3, 4, 5, 6])
def test_chip_conservation_random_play(num_players):
    rng = random.Random(num_players)
    for _ in range(3000):
        stack = rng.choice([20, 50, 100, 200])
        eng = PokerEngine(num_players, stack, 1, 2, rng=rng)
        eng.reset_hand(button=rng.randrange(num_players), stacks=[stack] * num_players)
        steps = 0
        while not eng.hand_over:
            mask = env.legal_mask(eng)
            assert mask.any()
            a = env.sample_from_mask(mask, rng)
            eng.apply_action(env.action_to_move(eng, a))
            steps += 1
            assert steps < 500
        assert sum(eng.result_deltas()) == 0
        assert all(s >= 0 for s in eng.stacks)
        assert sum(eng.stacks) == num_players * stack


def test_heads_up_blinds_and_first_actor():
    eng = PokerEngine(2, 200, 1, 2)
    eng.reset_hand(button=0)
    # Heads-up: button (seat 0) posts the small blind and acts first preflop.
    assert eng.street_committed[0] == 1
    assert eng.street_committed[1] == 2
    assert eng.current_bet == 2
    assert eng.current_player == 0


def test_six_max_blind_positions_and_utg():
    eng = PokerEngine(6, 200, 1, 2)
    eng.reset_hand(button=0)
    assert eng.street_committed[1] == 1   # small blind left of button
    assert eng.street_committed[2] == 2   # big blind
    assert eng.current_player == 3        # UTG acts first


def test_fold_out_awards_pot_to_last_player():
    eng = PokerEngine(3, 200, 1, 2)
    eng.reset_hand(button=0)
    # Everyone folds to the big blind.
    from poker.engine import ActionType
    while not eng.hand_over:
        p = eng.current_player
        if eng.to_call(p) > 0:
            eng.apply_action(ActionType.FOLD)
        else:
            eng.apply_action(ActionType.CHECK)
    deltas = eng.result_deltas()
    assert sum(deltas) == 0
    # Button (seat 0) folds having posted nothing; SB (seat 1) folds losing 1;
    # BB (seat 2) wins the dead small blind, netting +1 (its own BB is returned).
    assert deltas == [0, -1, 1]


def test_all_in_runout_completes_board():
    from poker.engine import ActionType
    eng = PokerEngine(2, 50, 1, 2)
    eng.reset_hand(button=0)
    # Button shoves, big blind calls -> board must run out to 5 cards.
    eng.apply_action(ActionType.ALL_IN, to_amount=eng.street_committed[0] + eng.stacks[0])
    if not eng.hand_over:
        eng.apply_action(ActionType.CALL)
    assert eng.hand_over
    assert len(eng.board) == 5


def test_short_all_in_does_not_reopen_reraise():
    # 3-handed, blinds 1/2, button seat0. Seat2 is short (8 chips).
    from poker.engine import ActionType
    from poker import env
    eng = PokerEngine(3, 200, 1, 2)
    eng.reset_hand(button=0, stacks=[200, 200, 8])
    assert eng.current_player == 0
    eng.apply_action(ActionType.RAISE, to_amount=6)   # seat0 full raise (min_raise -> 4)
    assert eng.current_player == 1
    eng.apply_action(ActionType.CALL)                 # seat1 calls to 6
    assert eng.current_player == 2
    eng.apply_action(ActionType.ALL_IN)               # seat2 shoves to 8 (increment 2 < 4)
    # Back to seat0, who already acted: may only call the extra or fold.
    assert eng.current_player == 0
    types = {a.type for a in eng.legal_actions()}
    assert ActionType.RAISE not in types
    assert ActionType.ALL_IN not in types
    assert {ActionType.FOLD, ActionType.CALL} <= types
    mask = env.legal_mask(eng)
    assert not mask[env.A_RAISE_HALF] and not mask[env.A_RAISE_POT] and not mask[env.A_RAISE_2POT]
    assert not mask[env.A_ALLIN]
    assert mask[env.A_CALL] and mask[env.A_FOLD]


def test_full_raise_reopens_reraise():
    from poker.engine import ActionType
    eng = PokerEngine(3, 200, 1, 2)
    eng.reset_hand(button=0, stacks=[200, 200, 200])
    eng.apply_action(ActionType.RAISE, to_amount=6)    # seat0 full raise
    eng.apply_action(ActionType.CALL)                  # seat1 calls
    eng.apply_action(ActionType.RAISE, to_amount=20)   # seat2 full re-raise (incr 14 >= 4)
    # Seat0 faced a legitimate full raise and may re-raise again.
    assert eng.current_player == 0
    types = {a.type for a in eng.legal_actions()}
    assert ActionType.RAISE in types or ActionType.ALL_IN in types


def _make_settled_engine(committed, folded, button=0):
    eng = PokerEngine(len(committed), 200, 1, 2)
    eng.in_hand = [True] * len(committed)
    eng.committed = list(committed)
    eng.folded = list(folded)
    eng.button = button
    return eng


def test_side_pot_split_by_contribution_levels():
    # p0 all-in 50 with the best hand, p1 and p2 in for 100 each.
    eng = _make_settled_engine([50, 100, 100], [False, False, False])
    winnings = eng._distribute_side_pots({0: 300, 1: 200, 2: 100})
    assert winnings == [150, 100, 0]
    assert sum(winnings) == sum(eng.committed)


def test_side_pot_with_a_folded_contributor():
    eng = _make_settled_engine([50, 100, 100], [False, False, True])
    winnings = eng._distribute_side_pots({0: 300, 1: 200})
    assert winnings == [150, 100, 0]
    assert sum(winnings) == sum(eng.committed)


def test_uncalled_bet_is_returned():
    # p0 raises to 100, p1 (blind of 2) folds -> p0 wins the 2, gets 98 back.
    eng = _make_settled_engine([100, 2, 0], [False, True, True])
    winnings = eng._distribute_side_pots({0: 999})  # uncontested single winner
    assert winnings[0] == 102
    assert sum(winnings) == sum(eng.committed)


def test_even_split_pot():
    eng = _make_settled_engine([6, 6, 0], [False, False, True], button=0)
    winnings = eng._distribute_side_pots({0: 500, 1: 500})  # tie
    assert winnings == [6, 6, 0]


def test_split_pot_odd_chip_goes_to_earliest_after_button():
    # Three-way equal pot of 3, seats 0 and 1 tie for best; odd chip to the
    # earliest seat left of the button (seat 1 when button is seat 0).
    eng = _make_settled_engine([1, 1, 1], [False, False, False], button=0)
    winnings = eng._distribute_side_pots({0: 500, 1: 500, 2: 100})
    assert winnings == [1, 2, 0]
    assert sum(winnings) == 3
