"""No-limit Texas Hold'em hand engine.

The engine plays out a single hand. Drive it like this:

    eng = PokerEngine(num_players=6, starting_stack=200, small_blind=1, big_blind=2)
    eng.reset_hand(button=0)
    while not eng.hand_over:
        p = eng.current_player
        options = eng.legal_actions()
        eng.apply_action(ActionType.CALL)      # or FOLD / RAISE(amount) / ALL_IN
    deltas = eng.result_deltas()               # chips won/lost this hand, per seat

Chips are removed from a player's stack the moment they are committed, and pots
are paid back at showdown, so `stacks` is always the live chip count.

Betting is standard no-limit: a raise must be at least the size of the previous
full raise (min-raise), an all-in below a full raise is allowed, and side pots
are formed from per-player contribution levels at showdown.
"""
from __future__ import annotations

import enum
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .cards import new_deck
from .evaluator import evaluate7

# Streets
PREFLOP, FLOP, TURN, RIVER = 0, 1, 2, 3
STREET_NAMES = {PREFLOP: "Preflop", FLOP: "Flop", TURN: "Turn", RIVER: "River"}


class ActionType(enum.IntEnum):
    FOLD = 0
    CHECK = 1       # only when nothing to call
    CALL = 2        # match the current bet (may be an all-in call for less)
    RAISE = 3       # raise to a given total street commitment
    ALL_IN = 4      # shove entire remaining stack


@dataclass
class LegalAction:
    type: ActionType
    # For RAISE / ALL_IN: the *total* amount this player will have committed this
    # street after the action (i.e. "raise to"). None for FOLD/CHECK/CALL.
    to_amount: Optional[int] = None
    # Convenience: the incremental chips this action costs from the stack now.
    cost: int = 0

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        if self.to_amount is not None:
            return f"{self.type.name}(to={self.to_amount}, cost={self.cost})"
        return f"{self.type.name}(cost={self.cost})"


class PokerEngine:
    def __init__(
        self,
        num_players: int,
        starting_stack: int = 200,
        small_blind: int = 1,
        big_blind: int = 2,
        rng: Optional[random.Random] = None,
    ):
        if num_players < 2:
            raise ValueError("need at least 2 players")
        self.num_players = num_players
        self.starting_stack = starting_stack
        self.small_blind = small_blind
        self.big_blind = big_blind
        self.rng = rng or random.Random()

        # Persistent across hands (chip counts carry over).
        self.stacks: List[int] = [starting_stack] * num_players

        self._init_hand_state()

    # ------------------------------------------------------------------ setup
    def _init_hand_state(self) -> None:
        n = self.num_players
        self.button = 0
        self.street = PREFLOP
        self.board: List[int] = []
        self.hole: List[List[int]] = [[] for _ in range(n)]
        self.folded = [False] * n
        self.all_in = [False] * n
        self.in_hand = [False] * n            # dealt in this hand (had chips)
        self.committed = [0] * n              # total chips into pot this hand
        self.street_committed = [0] * n       # chips into pot this street
        self.to_act = [False] * n             # still owes an action this street
        self.may_raise = [False] * n          # holds the right to (re)raise this street
        self.stack_at_hand_start: List[int] = list(self.stacks)
        self.current_bet = 0
        self.min_raise = self.big_blind
        self.current_player: Optional[int] = None
        self.hand_over = True
        self.deck: List[int] = []
        self._payouts: Optional[List[int]] = None
        self.last_aggressor: Optional[int] = None

    def reset_hand(self, button: int, stacks: Optional[Sequence[int]] = None,
                   deck: Optional[Sequence[int]] = None) -> None:
        """Begin a new hand. `stacks` overrides the current stacks (used by the
        trainer to start every hand with equal stacks). `deck` supplies a
        pre-arranged 52-card order instead of a fresh shuffle (used by the
        Tazza cheat mechanics to rig the deal on the in-memory deck)."""
        n = self.num_players
        if stacks is not None:
            self.stacks = list(stacks)
        self._init_hand_state()
        self.button = button % n

        # Players with chips are dealt in.
        self.in_hand = [self.stacks[i] > 0 for i in range(n)]
        if sum(self.in_hand) < 2:
            raise ValueError("need at least 2 players with chips")

        if deck is not None:
            if sorted(deck) != list(range(52)):
                raise ValueError("rigged deck must be a permutation of 0..51")
            self.deck = list(deck)
        else:
            self.deck = new_deck(self.rng)
        # Deal two hole cards to each seated player.
        for i in range(n):
            if self.in_hand[i]:
                self.hole[i] = [self.deck.pop(), self.deck.pop()]

        self.hand_over = False
        self._post_blinds()

    def _active_order(self, start: int) -> List[int]:
        """Seat indices starting at `start`, wrapping, that are dealt in."""
        n = self.num_players
        return [(start + k) % n for k in range(n) if self.in_hand[(start + k) % n]]

    def _post_blinds(self) -> None:
        n = self.num_players
        seated = [i for i in range(n) if self.in_hand[i]]
        heads_up = len(seated) == 2

        if heads_up:
            # Heads-up: the button posts the small blind and acts first preflop.
            sb_pos = self.button
            bb_pos = self._next_seated(self.button)
        else:
            sb_pos = self._next_seated(self.button)
            bb_pos = self._next_seated(sb_pos)

        self._commit(sb_pos, self.small_blind)
        self._commit(bb_pos, self.big_blind)
        self.current_bet = max(self.street_committed)
        self.min_raise = self.big_blind

        # Everyone dealt in and not all-in still owes an action this street.
        for i in range(n):
            self.to_act[i] = self.in_hand[i] and not self.all_in[i]
            self.may_raise[i] = self.in_hand[i] and not self.all_in[i]

        # First to act preflop: left of the big blind (UTG); heads-up, the SB/button.
        first = self.button if heads_up else self._next_seated(bb_pos)
        self.last_aggressor = bb_pos
        self.current_player = self._first_actor_from(first)
        # Blinds that went all-in can't act; if nobody can act, resolve.
        if self.current_player is None:
            self._end_betting_round()

    # -------------------------------------------------------------- utilities
    def _next_seated(self, pos: int) -> int:
        n = self.num_players
        for k in range(1, n + 1):
            q = (pos + k) % n
            if self.in_hand[q]:
                return q
        return pos

    def _first_actor_from(self, start: int) -> Optional[int]:
        """First seat from `start` (inclusive) that can act right now."""
        n = self.num_players
        for k in range(n):
            q = (start + k) % n
            if self.in_hand[q] and not self.folded[q] and not self.all_in[q] and self.to_act[q]:
                return q
        return None

    def _commit(self, p: int, amount: int) -> int:
        """Move up to `amount` chips from p's stack into the pot. Returns the
        actual amount committed (capped by stack); marks all-in if stack hits 0."""
        amount = min(amount, self.stacks[p])
        self.stacks[p] -= amount
        self.committed[p] += amount
        self.street_committed[p] += amount
        if self.stacks[p] == 0:
            self.all_in[p] = True
            self.to_act[p] = False
        return amount

    @property
    def pot(self) -> int:
        return sum(self.committed)

    def num_active(self) -> int:
        """Players still in the hand (not folded)."""
        return sum(1 for i in range(self.num_players)
                   if self.in_hand[i] and not self.folded[i])

    def _num_can_act(self) -> int:
        """Players who could still make a betting decision on a future street."""
        return sum(1 for i in range(self.num_players)
                   if self.in_hand[i] and not self.folded[i] and not self.all_in[i])

    def to_call(self, p: int) -> int:
        return max(0, self.current_bet - self.street_committed[p])

    # ------------------------------------------------------------ legal moves
    def legal_actions(self) -> List[LegalAction]:
        p = self.current_player
        if p is None:
            return []
        opts: List[LegalAction] = []
        need = self.to_call(p)
        stack = self.stacks[p]

        if need == 0:
            opts.append(LegalAction(ActionType.CHECK, cost=0))
        else:
            # Fold only makes sense when facing a bet.
            opts.append(LegalAction(ActionType.FOLD, cost=0))
            call_cost = min(need, stack)
            opts.append(LegalAction(ActionType.CALL, cost=call_cost))

        # Raising: only if the player can put in more than a call AND still holds
        # the right to raise (a sub-minimum all-in does not reopen this right to
        # players who have already acted).
        if stack > need and self.may_raise[p]:
            all_in_to = self.street_committed[p] + stack       # shove "raise to"
            min_raise_to = self.current_bet + self.min_raise
            if all_in_to > min_raise_to:
                # A normal (below-all-in) min raise is available.
                opts.append(LegalAction(ActionType.RAISE, to_amount=min_raise_to,
                                        cost=min_raise_to - self.street_committed[p]))
            # An all-in that raises is available when stack > need.
            opts.append(LegalAction(ActionType.ALL_IN, to_amount=all_in_to, cost=stack))
        return opts

    def raise_to(self, total: int) -> LegalAction:
        """Build a RAISE action to a specific total street commitment, clamped to
        legal bounds. If the amount reaches the stack it becomes ALL_IN."""
        p = self.current_player
        assert p is not None
        stack = self.stacks[p]
        max_to = self.street_committed[p] + stack
        min_to = self.current_bet + self.min_raise
        total = max(min_to, min(total, max_to))
        cost = total - self.street_committed[p]
        if total >= max_to:
            return LegalAction(ActionType.ALL_IN, to_amount=max_to, cost=stack)
        return LegalAction(ActionType.RAISE, to_amount=total, cost=cost)

    # -------------------------------------------------------------- apply move
    def apply_action(self, action: ActionType | LegalAction, to_amount: Optional[int] = None) -> None:
        if self.hand_over:
            raise RuntimeError("hand is over")
        p = self.current_player
        if p is None:
            raise RuntimeError("no player to act")

        if isinstance(action, LegalAction):
            atype = action.type
            to_amount = action.to_amount
        else:
            atype = action

        need = self.to_call(p)

        if atype == ActionType.FOLD:
            self.folded[p] = True
            self.to_act[p] = False

        elif atype == ActionType.CHECK:
            if need != 0:
                raise ValueError("cannot check facing a bet")
            self.to_act[p] = False

        elif atype == ActionType.CALL:
            self._commit(p, need)
            self.to_act[p] = False

        elif atype in (ActionType.RAISE, ActionType.ALL_IN):
            stack = self.stacks[p]
            if atype == ActionType.ALL_IN or to_amount is None:
                total = self.street_committed[p] + stack
            else:
                total = to_amount
            total = min(total, self.street_committed[p] + stack)
            increment = total - self.current_bet
            if increment <= 0:
                # Not actually a raise (short all-in that only calls): treat as call.
                self._commit(p, need)
                self.to_act[p] = False
            else:
                is_full_raise = increment >= self.min_raise
                self._commit(p, total - self.street_committed[p])
                self.current_bet = total
                self.last_aggressor = p
                self.to_act[p] = False
                if is_full_raise:
                    self.min_raise = increment
                # Reopen action for everyone who now owes chips. A full raise (or
                # bet) reopens full re-raise rights; a sub-minimum all-in only lets
                # players who had ALREADY acted call or fold — they do not regain
                # the right to re-raise (standard no-limit rule).
                for q in range(self.num_players):
                    if (self.in_hand[q] and not self.folded[q]
                            and not self.all_in[q] and q != p
                            and self.street_committed[q] < self.current_bet):
                        already_acted = not self.to_act[q]
                        self.to_act[q] = True
                        if is_full_raise:
                            self.may_raise[q] = True
                        elif already_acted:
                            self.may_raise[q] = False
        else:
            raise ValueError(f"unknown action {atype}")

        self._advance_after_action()

    def _advance_after_action(self) -> None:
        # Everyone folded but one -> that player wins uncontested.
        if self.num_active() == 1:
            self._settle()
            return

        nxt = self._first_actor_from((self.current_player + 1) % self.num_players)
        if nxt is not None:
            self.current_player = nxt
        else:
            self._end_betting_round()

    def _end_betting_round(self) -> None:
        # If at most one player can still act, no more betting is possible: run
        # the board out to showdown.
        if self._num_can_act() <= 1:
            self._run_out_and_settle()
            return

        if self.street == RIVER:
            self._settle()
            return

        self._deal_next_street()

    def _deal_next_street(self) -> None:
        if self.street == PREFLOP:
            self.board += [self.deck.pop() for _ in range(3)]   # flop
        else:
            self.board.append(self.deck.pop())                  # turn / river
        self.street += 1

        # Reset street betting state.
        for i in range(self.num_players):
            self.street_committed[i] = 0
            active = self.in_hand[i] and not self.folded[i] and not self.all_in[i]
            self.to_act[i] = active
            self.may_raise[i] = active
        self.current_bet = 0
        self.min_raise = self.big_blind
        self.last_aggressor = None

        first = self._first_actor_from(self._next_seated(self.button))
        if first is None:
            self._end_betting_round()
        else:
            self.current_player = first

    def _run_out_and_settle(self) -> None:
        """Deal any remaining community cards (no betting) and settle."""
        while len(self.board) < 5 and self.num_active() > 1:
            if len(self.board) < 3:
                self.board += [self.deck.pop() for _ in range(3)]
            else:
                self.board.append(self.deck.pop())
        self.street = RIVER
        self._settle()

    # ---------------------------------------------------------------- payouts
    def _settle(self) -> None:
        n = self.num_players
        winnings = [0] * n

        active = [i for i in range(n) if self.in_hand[i] and not self.folded[i]]
        if len(active) == 1:
            # Uncontested: sole survivor wins everything they are eligible for
            # (which, for a fold-out, is the whole pot).
            winnings = self._distribute_side_pots({active[0]: None})
        else:
            scores = {i: evaluate7(self.hole[i] + self.board) for i in active}
            winnings = self._distribute_side_pots(scores)

        for i in range(n):
            self.stacks[i] += winnings[i]

        self._winnings = winnings
        self._scores = None
        self.current_player = None
        self.hand_over = True

    def _distribute_side_pots(self, scores: dict) -> List[int]:
        """Build side pots from contribution levels and award each to the best
        eligible (non-folded) hand. `scores` maps eligible seat -> hand score
        (or None if it's an uncontested single winner)."""
        n = self.num_players
        winnings = [0] * n
        remaining = list(self.committed)
        eligible_all = set(scores.keys())

        while True:
            contributors = [i for i in range(n) if remaining[i] > 0]
            if not contributors:
                break
            level = min(remaining[i] for i in contributors)
            pot_amount = 0
            for i in contributors:
                remaining[i] -= level
                pot_amount += level

            eligible = [i for i in contributors if i in eligible_all]
            if not eligible:
                # Only folded players contributed at this level. This is an
                # uncalled amount; return it to its contributor(s).
                for i in contributors:
                    winnings[i] += level
                continue

            if len(scores) == 1:  # uncontested fold-out
                winners = eligible
            else:
                best = max(scores[i] for i in eligible)
                winners = [i for i in eligible if scores[i] == best]

            share = pot_amount // len(winners)
            odd = pot_amount - share * len(winners)
            for w in winners:
                winnings[w] += share
            # Odd chips go to the earliest seat left of the button.
            order = sorted(winners, key=lambda i: (i - (self.button + 1)) % n)
            for k in range(odd):
                winnings[order[k]] += 1
        return winnings

    def result_deltas(self) -> List[int]:
        """Chips won (+) or lost (-) this hand, per seat."""
        if not self.hand_over:
            raise RuntimeError("hand not over")
        return [self.stacks[i] - self.stack_at_hand_start[i] for i in range(self.num_players)]

    def hand_scores(self) -> dict:
        """Final hand scores for non-folded players (for a showdown display)."""
        active = [i for i in range(self.num_players)
                  if self.in_hand[i] and not self.folded[i]]
        if len(active) <= 1:
            return {}
        return {i: evaluate7(self.hole[i] + self.board) for i in active}
