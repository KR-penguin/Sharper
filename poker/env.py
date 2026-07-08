"""RL-facing view of the poker engine.

Turns the engine into something an agent can consume:
  * `encode_obs`   - a fixed-length float observation vector for the player to act
  * `legal_mask`   - a boolean mask over the discrete action set
  * `action_to_move` - map a discrete action index to a concrete engine move

The discrete action set (pot-relative bet sizing) is:
    0  FOLD
    1  CHECK / CALL
    2  RAISE ~0.5x pot
    3  RAISE ~1.0x pot
    4  RAISE ~2.0x pot
    5  ALL-IN
"""
from __future__ import annotations

import numpy as np

from .engine import PokerEngine, ActionType, LegalAction, PREFLOP, FLOP, TURN, RIVER
from .evaluator import evaluate7, hand_category

# Discrete actions
A_FOLD = 0
A_CALL = 1
A_RAISE_HALF = 2
A_RAISE_POT = 3
A_RAISE_2POT = 4
A_ALLIN = 5
NUM_ACTIONS = 6

RAISE_FRACTIONS = {A_RAISE_HALF: 0.5, A_RAISE_POT: 1.0, A_RAISE_2POT: 2.0}

MAX_SEATS = 6           # observation is padded to this many seats
_PER_SEAT = 5           # features encoded per seat


def obs_dim() -> int:
    # hole(52) + board(52) + street(4) + made-hand category(9)
    # + scalars(9) + per-seat(MAX_SEATS * 5)
    return 52 + 52 + 4 + 9 + 9 + MAX_SEATS * _PER_SEAT


OBS_DIM = obs_dim()


def encode_obs(eng: PokerEngine, p: int) -> np.ndarray:
    """Encode the state from seat p's perspective as a float32 vector."""
    v = np.zeros(OBS_DIM, dtype=np.float32)
    ss = float(eng.starting_stack)
    i = 0

    # Hole cards (multi-hot)
    for c in eng.hole[p]:
        v[i + c] = 1.0
    i += 52
    # Board (multi-hot)
    for c in eng.board:
        v[i + c] = 1.0
    i += 52
    # Street one-hot
    v[i + eng.street] = 1.0
    i += 4
    # Current made-hand category (needs >= 5 cards)
    known = eng.hole[p] + eng.board
    if len(known) >= 5:
        cat = hand_category(evaluate7(known))
        v[i + cat] = 1.0
    i += 9

    # Scalars
    pot = eng.pot
    need = eng.to_call(p)
    scalars = [
        pot / ss,
        need / ss,
        eng.stacks[p] / ss,
        eng.street_committed[p] / ss,
        eng.committed[p] / ss,
        (need / (pot + need)) if need > 0 else 0.0,        # pot odds
        eng.num_active() / eng.num_players,
        eng.min_raise / ss,
        ((p - eng.button) % eng.num_players) / eng.num_players,  # position vs button
    ]
    for s in scalars:
        v[i] = float(s)
        i += 1

    # Per-seat block, relative to p (offset 0 = self, 1 = next to act, ...)
    n = eng.num_players
    for k in range(MAX_SEATS):
        base = i + k * _PER_SEAT
        if k < n:
            seat = (p + k) % n
            active = eng.in_hand[seat] and not eng.folded[seat]
            v[base + 0] = 1.0 if active else 0.0
            v[base + 1] = 1.0 if eng.all_in[seat] else 0.0
            v[base + 2] = eng.stacks[seat] / ss
            v[base + 3] = eng.street_committed[seat] / ss
            v[base + 4] = eng.committed[seat] / ss
    i += MAX_SEATS * _PER_SEAT

    return v


def legal_mask(eng: PokerEngine) -> np.ndarray:
    """Boolean mask (length NUM_ACTIONS) of currently legal discrete actions."""
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    p = eng.current_player
    if p is None:
        return mask
    need = eng.to_call(p)
    stack = eng.stacks[p]

    # Fold only when facing a bet (never fold for free).
    if need > 0:
        mask[A_FOLD] = True
    # Check/Call is always available.
    mask[A_CALL] = True

    # Aggression possible only with room beyond a call AND a live right to raise
    # (a sub-minimum all-in does not reopen re-raise rights to players who acted).
    if stack > need and eng.may_raise[p]:
        min_raise_to = eng.current_bet + eng.min_raise
        all_in_to = eng.street_committed[p] + stack
        for a, frac in RAISE_FRACTIONS.items():
            target = eng.current_bet + max(eng.min_raise, int(round(frac * (eng.pot + need))))
            # Only offer as a distinct raise if it is a real raise strictly below all-in.
            if min_raise_to <= target < all_in_to:
                mask[a] = True
        mask[A_ALLIN] = True
    return mask


def action_to_move(eng: PokerEngine, action: int) -> LegalAction:
    """Translate a (legal) discrete action index into a concrete engine move."""
    p = eng.current_player
    assert p is not None
    need = eng.to_call(p)

    if action == A_FOLD:
        return LegalAction(ActionType.FOLD)
    if action == A_CALL:
        if need == 0:
            return LegalAction(ActionType.CHECK)
        return LegalAction(ActionType.CALL, cost=min(need, eng.stacks[p]))
    if action == A_ALLIN:
        to = eng.street_committed[p] + eng.stacks[p]
        return LegalAction(ActionType.ALL_IN, to_amount=to, cost=eng.stacks[p])
    if action in RAISE_FRACTIONS:
        frac = RAISE_FRACTIONS[action]
        target = eng.current_bet + max(eng.min_raise, int(round(frac * (eng.pot + need))))
        return eng.raise_to(target)
    raise ValueError(f"bad action {action}")


def sample_from_mask(mask: np.ndarray, rng) -> int:
    idx = np.flatnonzero(mask)
    return int(rng.choice(idx))
