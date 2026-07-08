"""AI cheating personalities.

Each AI seat gets an `AIPersona` describing how it plays the *meta* game of
cheating: how often it tries to rig the deal, how skilled its hands are, and how
much heat it will tolerate before playing it safe. The decision functions are
pure so they are trivial to unit-test.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Sequence

from poker.cards import parse_card

_MONSTERS = [("As", "Ah"), ("Ks", "Kh"), ("As", "Ks"), ("Qs", "Qh"), ("Ac", "Ad")]


@dataclass(frozen=True)
class AIPersona:
    name: str
    style: str          # short descriptor for the UI
    cheat_rate: float   # per-hand probability of attempting a stacked deal
    skill: float        # false shuffle / cut success rate
    nerve: float        # keeps cheating until suspicion reaches this level


def default_personas(num_ai: int) -> List[AIPersona]:
    pool = [
        AIPersona("아귀", "밑장의 달인", 0.16, 0.93, 90),
        AIPersona("곽철용", "허세와 배짱", 0.12, 0.64, 84),
        AIPersona("정마담", "판을 읽는 손", 0.09, 0.80, 74),
        AIPersona("짝귀", "잔기술꾼", 0.08, 0.72, 70),
        AIPersona("평경장", "노련한 타짜", 0.06, 0.86, 66),
        AIPersona("고니", "정석 승부사", 0.02, 0.88, 55),
    ]
    return pool[:num_ai]


def choose_monster(rng: random.Random) -> List[int]:
    a, b = rng.choice(_MONSTERS)
    return [parse_card(a), parse_card(b)]


def wants_predeal_cheat(persona: AIPersona, suspicion_level: float,
                        rng: random.Random) -> bool:
    """Whether this AI attempts to stack the deal this hand."""
    if suspicion_level >= persona.nerve:
        return False
    return rng.random() < persona.cheat_rate
