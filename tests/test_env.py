import random

import numpy as np

from poker.engine import PokerEngine
from poker import env


def test_obs_dim_matches_encoding():
    eng = PokerEngine(6, 200, 1, 2)
    eng.reset_hand(button=0)
    o = env.encode_obs(eng, eng.current_player)
    assert o.shape == (env.OBS_DIM,)
    assert o.dtype == np.float32
    assert np.isfinite(o).all()


def test_legal_mask_always_offers_an_action():
    rng = random.Random(0)
    for _ in range(2000):
        n = rng.randint(2, 6)
        eng = PokerEngine(n, rng.choice([20, 100]), 1, 2, rng=rng)
        eng.reset_hand(button=rng.randrange(n))
        while not eng.hand_over:
            mask = env.legal_mask(eng)
            assert mask.any()
            # Every masked-legal action must apply without error.
            for a in np.flatnonzero(mask):
                assert env.action_to_move(eng, int(a)) is not None
            eng.apply_action(env.action_to_move(eng, env.sample_from_mask(mask, rng)))


def test_fold_masked_when_check_available():
    eng = PokerEngine(2, 200, 1, 2)
    eng.reset_hand(button=0)
    # Drive to a spot where the player can check (no bet to call).
    from poker.engine import ActionType
    eng.apply_action(ActionType.CALL)   # button completes small blind
    # Now big blind can check; fold must not be offered.
    if eng.to_call(eng.current_player) == 0:
        mask = env.legal_mask(eng)
        assert not mask[env.A_FOLD]
        assert mask[env.A_CALL]
