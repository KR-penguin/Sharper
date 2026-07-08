"""GameService — orchestrates one cash-game table.

Owns the engine, the AI agents, and the Tazza cheat sessions for every seat, and
exposes a small imperative API the web layer calls. It holds no Flask state, so
it is unit-testable on its own.

Seat 0 is the human; seats 1..n-1 are AIs driven by the trained policy. It is a
cash game: stacks persist and anyone short is auto-rebought before a new hand.
"""
from __future__ import annotations

import random
from typing import List, Optional

from poker.cards import new_deck, parse_card
from poker.engine import PokerEngine, ActionType, LegalAction, STREET_NAMES
from poker.evaluator import evaluate7, hand_category_name
from poker import cheats
from ai.agents import PolicyAgent, TightAgent

from . import ai_tazza

HUMAN_SEAT = 0


class GameService:
    def __init__(self, model=None, num_players: int = 6, starting_stack: int = 200,
                 small_blind: int = 1, big_blind: int = 2, seed: Optional[int] = None):
        self.n = num_players
        self.starting_stack = starting_stack
        self.sb = small_blind
        self.bb = big_blind
        self.rng = random.Random(seed)

        self.engine = PokerEngine(num_players, starting_stack, small_blind, big_blind,
                                  rng=self.rng)
        self.ai_agent = PolicyAgent(model, deterministic=False) if model is not None \
            else TightAgent(self.rng)

        personas = ai_tazza.default_personas(num_players - 1)
        self.personas = {seat: personas[seat - 1] for seat in range(1, num_players)}
        self.names = {HUMAN_SEAT: "You"}
        for seat in range(1, num_players):
            self.names[seat] = self.personas[seat].name

        self.sessions = {s: cheats.TazzaSession(s, random.Random(self.rng.randrange(1 << 30)))
                         for s in range(num_players)}

        self.button = self.rng.randrange(num_players)
        self.hand_no = 0
        self.total_rebuys = 0               # chips injected via rebuys (telemetry)
        self.log: List[str] = []
        self.state = "idle"                 # idle | awaiting_human | hand_over
        self.last_results: Optional[dict] = None
        self.rig_info: Optional[dict] = None

    # ------------------------------------------------------------------ public
    def new_game(self) -> None:
        self.engine.stacks = [self.starting_stack] * self.n
        self.button = self.rng.randrange(self.n)
        self.hand_no = 0
        self.total_rebuys = 0
        self.log = []
        self.state = "idle"
        self.last_results = None
        self.rig_info = None
        self._log("새 게임을 시작합니다. 행운을 빕니다… 필요하면 실력 말고 '기술'도.")

    def start_hand(self, human_rig: Optional[dict] = None) -> None:
        if self.state == "awaiting_human":
            return
        self._rebuy_short_stacks()
        self.button = (self.button + 1) % self.n
        self.hand_no += 1
        self.last_results = None
        self.rig_info = None
        for s in self.sessions.values():
            s.new_hand()

        deck = self._decide_deck(human_rig)
        self.engine.reset_hand(button=self.button, deck=deck)

        self._log(f"── {self.hand_no}번째 판 (딜러: {self.names[self.button]}) ──")
        self._log_blinds()
        self.state = "awaiting_human"
        self._run_until_human_or_over()

    def human_action(self, kind: str, amount: Optional[int] = None) -> None:
        if self.state != "awaiting_human":
            return
        e, seat = self.engine, HUMAN_SEAT
        if e.current_player != seat:
            return
        to_call = e.to_call(seat)
        move = self._human_move(kind, amount, to_call)
        if move is None:
            return
        self._log(f"[당신] {self._describe_move(move)}")
        e.apply_action(move)
        self._run_until_human_or_over()

    def human_stash(self) -> None:
        if self.state != "awaiting_human" or self.engine.current_player != HUMAN_SEAT:
            return
        sess = self.sessions[HUMAN_SEAT]
        card = sess.stash_from_deck(self.engine)
        if card is None:
            self._log("[당신] 지금은 카드를 숨길 수 없다.")
        else:
            self._log(f"[당신] 덱 위 카드를 손바닥에 숨겼다 (스태시). 의심도 {sess.susp.level:.0f}")

    def human_swap(self, hole_index: int) -> None:
        if self.state != "awaiting_human" or self.engine.current_player != HUMAN_SEAT:
            return
        sess = self.sessions[HUMAN_SEAT]
        swapped = sess.swap_in_stashed(self.engine, hole_index)
        if swapped is None:
            self._log("[당신] 지금은 바꿔치기할 수 없다.")
        else:
            self._log(f"[당신] 숨긴 카드로 밑장을 바꿔치기했다! 의심도 {sess.susp.level:.0f}")

    # -------------------------------------------------------------- internals
    def _rebuy_short_stacks(self) -> None:
        for i in range(self.n):
            if self.engine.stacks[i] < self.bb:
                self.total_rebuys += self.starting_stack - self.engine.stacks[i]
                self.engine.stacks[i] = self.starting_stack
                self._log(f"{self.names[i]} 리바이 (+{self.starting_stack})")

    def _decide_deck(self, human_rig: Optional[dict]) -> List[int]:
        base = new_deck(self.rng)
        in_hand = [self.engine.stacks[i] >= self.bb or self.engine.stacks[i] > 0
                   for i in range(self.n)]

        if human_rig and human_rig.get("cards"):
            cards = [parse_card(c) for c in human_rig["cards"]]
            sess = self.sessions[HUMAN_SEAT]
            deck, report, held = sess.rig_deck(
                base, in_hand, cards,
                do_false_shuffle=human_rig.get("false_shuffle", True),
                do_false_cut=human_rig.get("false_cut", True))
            self.rig_info = {"seat": HUMAN_SEAT, "held": held}
            self._log(f"[당신] 밑장 설계… {report}")
            return deck

        order = list(range(1, self.n))
        self.rng.shuffle(order)
        for seat in order:
            persona = self.personas[seat]
            sess = self.sessions[seat]
            if ai_tazza.wants_predeal_cheat(persona, sess.susp.level, self.rng):
                monster = ai_tazza.choose_monster(self.rng)
                deck, report, held = sess.rig_deck(
                    base, in_hand, monster,
                    shuffle_skill=persona.skill, cut_skill=persona.skill)
                self.rig_info = {"seat": seat, "held": held}
                return deck  # kept secret unless detected at showdown
        return base

    def _run_until_human_or_over(self) -> None:
        e = self.engine
        while not e.hand_over:
            p = e.current_player
            if p == HUMAN_SEAT:
                self.state = "awaiting_human"
                return
            self._ai_take_turn(p)
        self._settle_hand()

    def _ai_take_turn(self, seat: int) -> None:
        from poker import env
        e = self.engine
        to_call = e.to_call(seat)
        action = self.ai_agent.act(e, seat)
        mask = env.legal_mask(e)
        if not mask[action]:
            action = env.A_CALL
        move = env.action_to_move(e, action)
        self._log(f"{self.names[seat]}: {self._describe_move(move)}")
        e.apply_action(move)

    def _settle_hand(self) -> None:
        e = self.engine
        deltas = e.result_deltas()
        active = [i for i in range(self.n) if e.in_hand[i] and not e.folded[i]]
        contested = len(active) >= 2

        showdown = []
        if contested:
            for i in active:
                score = evaluate7(e.hole[i] + e.board)
                showdown.append({"seat": i, "name": self.names[i],
                                 "cards": [self._code(c) for c in e.hole[i]],
                                 "hand": hand_category_name(score)})

        caught = []
        for seat in range(self.n):
            sess = self.sessions[seat]
            cheated = sess.cheated_this_hand
            msg = sess.settle_hand(deltas[seat], self.bb, contested)
            if msg and cheated:
                fine = self._apply_caught_penalty(seat)
                caught.append({"seat": seat, "name": self.names[seat],
                               "fine": fine, "message": msg})
                self._log(f"⚠ {self.names[seat]} 딱 걸렸다! 밑장이 드러나 벌금 {fine} 지불.")

        winners = [{"seat": i, "name": self.names[i], "amount": deltas[i]}
                   for i in range(self.n) if deltas[i] > 0]
        self.last_results = {
            "deltas": deltas,
            "winners": winners,
            "showdown": showdown,
            "caught": caught,
            "board": [self._code(c) for c in e.board],
        }
        for w in winners:
            self._log(f"{w['name']} 이(가) {w['amount']} 획득")
        self.state = "hand_over"

    def _apply_caught_penalty(self, seat: int) -> int:
        e = self.engine
        pot = e.pot
        fine = min(e.stacks[seat], max(4 * self.bb, pot))
        e.stacks[seat] -= fine
        others = [i for i in range(self.n) if i != seat and e.in_hand[i]]
        if others:
            share, rem = divmod(fine, len(others))
            for i in others:
                e.stacks[i] += share
            for k in range(rem):
                e.stacks[others[k]] += 1
        self.sessions[seat].susp.level = 25.0
        return fine

    # ----------------------------------------------------------- move helpers
    def _human_move(self, kind: str, amount: Optional[int], to_call: int) -> Optional[LegalAction]:
        e, seat = self.engine, HUMAN_SEAT
        if kind == "fold":
            return LegalAction(ActionType.FOLD)
        if kind == "check":
            return LegalAction(ActionType.CHECK) if to_call == 0 \
                else LegalAction(ActionType.CALL, cost=min(to_call, e.stacks[seat]))
        if kind == "call":
            return LegalAction(ActionType.CHECK) if to_call == 0 \
                else LegalAction(ActionType.CALL, cost=min(to_call, e.stacks[seat]))
        if kind == "raise":
            return e.raise_to(int(amount if amount is not None else 0))
        if kind == "allin":
            to = e.street_committed[seat] + e.stacks[seat]
            return LegalAction(ActionType.ALL_IN, to_amount=to, cost=e.stacks[seat])
        return None

    def _describe_move(self, move: LegalAction) -> str:
        t = move.type
        if t == ActionType.FOLD:
            return "폴드"
        if t == ActionType.CHECK:
            return "체크"
        if t == ActionType.CALL:
            return f"콜 ({move.cost})"
        if t == ActionType.RAISE:
            return f"레이즈 → {move.to_amount}"
        if t == ActionType.ALL_IN:
            return f"올인 → {move.to_amount}"
        return str(t)

    def _code(self, card: int) -> str:
        from poker.cards import card_str
        return card_str(card)

    def _log(self, msg: str) -> None:
        self.log.append(msg)
        if len(self.log) > 200:
            self.log = self.log[-200:]

    def _log_blinds(self) -> None:
        e = self.engine
        posted = [(i, e.street_committed[i]) for i in range(self.n) if e.street_committed[i] > 0]
        for seat, amt in posted:
            role = "SB" if amt == self.sb else ("BB" if amt == self.bb else "블라인드")
            self._log(f"{self.names[seat]} {role} {amt}")
