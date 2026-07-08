"""Backend logic tests for the web GameService (no Flask, heuristic AI)."""
import random

from web.game_service import GameService, HUMAN_SEAT
from web.view_model import serialize
from poker.cards import parse_card


def _drive_human_to_showdown(gs, guard=400):
    """Human just checks/calls; run the hand to completion."""
    n = 0
    while gs.state == "awaiting_human" and n < guard:
        e = gs.engine
        gs.human_action("check" if e.to_call(HUMAN_SEAT) == 0 else "call")
        n += 1
    assert gs.engine.hand_over


def test_new_game_sets_even_stacks():
    gs = GameService(model=None, starting_stack=200, seed=0)
    gs.new_game()
    assert gs.engine.stacks == [200] * gs.n
    assert gs.state == "idle"


def test_full_hands_complete_and_conserve_chips():
    # Chips are conserved except for legitimate cash-game rebuys. Caught-cheat
    # fines are internal transfers, so total == initial + injected rebuy chips.
    gs = GameService(model=None, starting_stack=200, seed=7)
    gs.new_game()
    total = sum(gs.engine.stacks)
    for _ in range(60):
        gs.start_hand()
        _drive_human_to_showdown(gs)
        assert all(s >= 0 for s in gs.engine.stacks)
        assert gs.state == "hand_over"
    assert sum(gs.engine.stacks) == total + gs.total_rebuys


def test_human_fold_ends_participation():
    gs = GameService(model=None, starting_stack=200, seed=3)
    gs.new_game()
    gs.start_hand()
    if gs.state == "awaiting_human" and gs.engine.to_call(HUMAN_SEAT) > 0:
        gs.human_action("fold")
        assert gs.engine.folded[HUMAN_SEAT] or gs.engine.hand_over


def test_human_stacking_delivers_cards_when_stack_holds():
    gs = GameService(model=None, starting_stack=200, seed=1)
    gs.new_game()
    # Disable the skill rolls so the stack is guaranteed to hold.
    gs.start_hand(human_rig={"cards": ["As", "Ah"],
                             "false_shuffle": False, "false_cut": False})
    assert sorted(gs.engine.hole[HUMAN_SEAT]) == sorted([parse_card("As"), parse_card("Ah")])
    assert gs.sessions[HUMAN_SEAT].susp.level > 0


def test_stash_then_swap_updates_hole_and_suspicion():
    gs = GameService(model=None, starting_stack=200, seed=2)
    gs.new_game()
    gs.start_hand()
    if gs.state != "awaiting_human":
        return
    before = gs.sessions[HUMAN_SEAT].susp.level
    gs.human_stash()
    stashed = gs.sessions[HUMAN_SEAT].stashed_card
    if stashed is None:
        return
    gs.human_swap(0)
    assert gs.engine.hole[HUMAN_SEAT][0] == stashed
    assert gs.sessions[HUMAN_SEAT].susp.level > before
    # No duplicate cards remain in play.
    cards = [c for h in gs.engine.hole for c in h] + gs.engine.board
    assert len(cards) == len(set(cards))


def test_serialize_shape_is_stable():
    gs = GameService(model=None, starting_stack=200, seed=5)
    gs.new_game()
    gs.start_hand()
    data = serialize(gs)
    for key in ("seats", "board", "pot", "log", "human_suspicion", "state", "can_predeal"):
        assert key in data
    assert len(data["seats"]) == gs.n
    # The human's own cards are always visible; opponents' are hidden mid-hand.
    human = next(s for s in data["seats"] if s["is_human"])
    assert len(human["cards"]) == 2
