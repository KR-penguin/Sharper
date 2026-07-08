"""Agent interface + baseline opponents used for evaluation and human play."""
from __future__ import annotations

import random
from typing import Optional

import numpy as np

from poker import env
from poker.engine import PokerEngine
from .model import ActorCritic


class Agent:
    """Chooses a discrete action index given the engine and the seat to act."""
    name = "agent"

    def act(self, eng: PokerEngine, seat: int) -> int:
        raise NotImplementedError


class RandomAgent(Agent):
    name = "random"

    def __init__(self, rng: Optional[random.Random] = None):
        self.rng = rng or random.Random()

    def act(self, eng: PokerEngine, seat: int) -> int:
        mask = env.legal_mask(eng)
        return env.sample_from_mask(mask, self.rng)


class CallAgent(Agent):
    """Calling station: never folds, never raises."""
    name = "call"

    def act(self, eng: PokerEngine, seat: int) -> int:
        return env.A_CALL


class TightAgent(Agent):
    """Simple heuristic: fold weak, call medium, raise strong (by made-hand /
    hole-card strength). A non-trivial baseline that is better than random."""
    name = "tight"

    def __init__(self, rng: Optional[random.Random] = None):
        self.rng = rng or random.Random()

    def act(self, eng: PokerEngine, seat: int) -> int:
        from poker.evaluator import evaluate7, hand_category
        mask = env.legal_mask(eng)
        known = eng.hole[seat] + eng.board
        if len(known) >= 5:
            strength = hand_category(evaluate7(known))  # 0..8
        else:
            # Preflop: crude strength from ranks / pair / suited.
            r = sorted((c // 4 for c in eng.hole[seat]), reverse=True)
            suited = (eng.hole[seat][0] % 4) == (eng.hole[seat][1] % 4)
            pair = r[0] == r[1]
            strength = 0
            if pair:
                strength = 3 + (r[0] >= 8)
            elif r[0] >= 10 and r[1] >= 8:
                strength = 2 + suited
            elif r[0] >= 10 or (suited and r[0] - r[1] <= 2):
                strength = 1
        if strength >= 4 and mask[env.A_RAISE_POT]:
            return env.A_RAISE_POT
        if strength >= 3 and mask[env.A_RAISE_HALF]:
            return env.A_RAISE_HALF
        if strength >= 1:
            return env.A_CALL
        # Weak: fold if facing a bet, else check.
        return env.A_FOLD if mask[env.A_FOLD] else env.A_CALL


class PolicyAgent(Agent):
    """Wraps a trained ActorCritic network."""
    name = "policy"

    def __init__(self, model: ActorCritic, deterministic: bool = False):
        self.model = model
        self.deterministic = deterministic

    def act(self, eng: PokerEngine, seat: int) -> int:
        obs = env.encode_obs(eng, seat)
        mask = env.legal_mask(eng)
        action, _, _ = self.model.act(obs, mask, deterministic=self.deterministic)
        return action


def play_match(agents, num_players, hands, starting_stack=200, sb=1, bb=2, seed=0):
    """Play `hands` independent hands (equal stacks each hand) with the given
    list of agents, rotating the button. Returns average chips won per hand for
    each seat index, in big blinds per 100 hands (bb/100)."""
    rng = random.Random(seed)
    eng = PokerEngine(num_players, starting_stack, sb, bb, rng=rng)
    totals = [0] * num_players
    for h in range(hands):
        eng.reset_hand(button=h % num_players, stacks=[starting_stack] * num_players)
        while not eng.hand_over:
            p = eng.current_player
            a = agents[p].act(eng, p)
            mask = env.legal_mask(eng)
            if not mask[a]:
                a = env.A_CALL  # safety: fall back to a legal action
            eng.apply_action(env.action_to_move(eng, a))
        for i, d in enumerate(eng.result_deltas()):
            totals[i] += d
    return [(t / hands) / bb * 100 for t in totals]  # bb/100
