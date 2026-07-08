"""Serialize a GameService into a plain dict the frontend renders.

Keeping this in one place decouples the View (HTML/JS) from engine internals: the
browser never sees the engine, only this DTO.
"""
from __future__ import annotations

from poker.cards import card_str
from poker.engine import STREET_NAMES
from .game_service import GameService, HUMAN_SEAT


def _human_action_info(gs: GameService) -> dict:
    e, seat = gs.engine, HUMAN_SEAT
    stack = e.stacks[seat]
    to_call = e.to_call(seat)
    allin_to = e.street_committed[seat] + stack
    min_raise_to = e.current_bet + e.min_raise
    can_raise = stack > to_call and allin_to > min_raise_to
    return {
        "to_call": to_call,
        "call_cost": min(to_call, stack),
        "can_check": to_call == 0,
        "can_fold": to_call > 0,
        "can_raise": can_raise,
        "can_allin": stack > 0,
        "min_raise_to": min_raise_to if can_raise else allin_to,
        "max_raise_to": allin_to,
        "pot": e.pot,
        "my_stack": stack,
    }


def _seat_view(gs: GameService, i: int) -> dict:
    e = gs.engine
    # Opponents' cards are revealed only at a genuine showdown (>= 2 survivors);
    # a fold-out winner mucks, just like real poker.
    contested = sum(1 for j in range(gs.n) if e.in_hand[j] and not e.folded[j]) >= 2
    show = (i == HUMAN_SEAT) or (e.hand_over and contested and e.in_hand[i] and not e.folded[i])
    cards = [card_str(c) for c in e.hole[i]] if (show and e.hole[i]) else []
    return {
        "seat": i,
        "name": gs.names[i],
        "style": gs.personas[i].style if i in gs.personas else None,
        "is_human": i == HUMAN_SEAT,
        "stack": e.stacks[i],
        "bet": e.street_committed[i],
        "folded": e.folded[i],
        "allin": e.all_in[i],
        "in_hand": e.in_hand[i],
        "is_turn": (e.current_player == i) and not e.hand_over,
        "is_button": i == e.button,
        "cards": cards,
        "card_count": len(e.hole[i]),
    }


def serialize(gs: GameService) -> dict:
    e = gs.engine
    human_turn = (e.current_player == HUMAN_SEAT) and not e.hand_over \
        and gs.state == "awaiting_human"
    sess = gs.sessions[HUMAN_SEAT]
    return {
        "hand_no": gs.hand_no,
        "state": gs.state,
        "street": STREET_NAMES.get(e.street, "-") if gs.hand_no else "-",
        "board": [card_str(c) for c in e.board],
        "pot": e.pot,
        "button": e.button,
        "seats": [_seat_view(gs, i) for i in range(gs.n)],
        "human_turn": human_turn,
        "hand_over": e.hand_over,
        "action": _human_action_info(gs) if human_turn else None,
        "log": gs.log[-40:],
        "results": gs.last_results,
        "human_suspicion": round(sess.susp.level),
        "suspicion_threshold": sess.susp.THRESHOLD,
        "stashed": card_str(sess.stashed_card) if sess.stashed_card is not None else None,
        "can_predeal": gs.state in ("idle", "hand_over"),
        "can_stash": human_turn and sess.stashed_card is None and len(e.deck) > 6,
        "can_swap": human_turn and sess.stashed_card is not None,
        "big_blind": gs.bb,
    }
