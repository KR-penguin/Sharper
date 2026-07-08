"""PPO with self-play rollouts.

All seats share one `ActorCritic`. During a hand every decision is recorded, and
at showdown the seat's chip delta becomes the terminal reward for that seat's
last decision. Per-seat sub-trajectories are turned into advantages with GAE.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch
import torch.nn as nn

from poker.engine import PokerEngine
from poker import env
from .model import ActorCritic


@dataclass
class PPOConfig:
    num_players: int = 6
    starting_stack: int = 200
    small_blind: int = 1
    big_blind: int = 2
    steps_per_iter: int = 8192       # transitions collected per update
    gamma: float = 0.999
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    epochs: int = 4
    minibatch: int = 1024
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5

    @property
    def reward_scale(self) -> float:
        return float(self.starting_stack)


def compute_gae(rewards: List[float], values: List[float], gamma: float, lam: float):
    """GAE-lambda advantages for one terminal sub-trajectory (next value 0)."""
    T = len(rewards)
    adv = [0.0] * T
    last = 0.0
    for t in reversed(range(T)):
        next_v = values[t + 1] if t + 1 < T else 0.0
        delta = rewards[t] + gamma * next_v - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv


def collect_rollout(model: ActorCritic, cfg: PPOConfig, rng):
    """Play self-play hands until >= steps_per_iter transitions are gathered."""
    n = cfg.num_players
    ss = cfg.starting_stack
    eng = PokerEngine(n, ss, cfg.small_blind, cfg.big_blind, rng=rng)

    obs_buf, act_buf, logp_buf, val_buf, mask_buf = [], [], [], [], []
    adv_buf, ret_buf = [], []

    hands = 0
    reward_sum = 0.0
    while len(obs_buf) < cfg.steps_per_iter:
        eng.reset_hand(button=rng.randrange(n), stacks=[ss] * n)
        seat_steps = {i: [] for i in range(n)}
        while not eng.hand_over:
            p = eng.current_player
            o = env.encode_obs(eng, p)
            m = env.legal_mask(eng)
            a, logp, v = model.act(o, m, deterministic=False)
            eng.apply_action(env.action_to_move(eng, a))
            seat_steps[p].append((o, a, logp, v, m))

        deltas = eng.result_deltas()
        for seat, steps in seat_steps.items():
            if not steps:
                continue
            R = deltas[seat] / cfg.reward_scale
            reward_sum += R
            values = [s[3] for s in steps]
            rewards = [0.0] * (len(steps) - 1) + [R]
            adv = compute_gae(rewards, values, cfg.gamma, cfg.lam)
            for t, s in enumerate(steps):
                obs_buf.append(s[0]); act_buf.append(s[1]); logp_buf.append(s[2])
                val_buf.append(s[3]); mask_buf.append(s[4])
                adv_buf.append(adv[t]); ret_buf.append(adv[t] + values[t])
        hands += 1

    batch = {
        "obs": torch.as_tensor(np.array(obs_buf), dtype=torch.float32),
        "actions": torch.as_tensor(np.array(act_buf), dtype=torch.long),
        "old_logp": torch.as_tensor(np.array(logp_buf), dtype=torch.float32),
        "masks": torch.as_tensor(np.array(mask_buf), dtype=torch.bool),
        "returns": torch.as_tensor(np.array(ret_buf), dtype=torch.float32),
        "advantages": torch.as_tensor(np.array(adv_buf), dtype=torch.float32),
    }
    stats = {"hands": hands, "transitions": len(obs_buf),
             "avg_reward": reward_sum / max(1, hands * n)}
    return batch, stats


def ppo_update(model: ActorCritic, optimizer, batch, cfg: PPOConfig):
    obs = batch["obs"]; actions = batch["actions"]; masks = batch["masks"]
    old_logp = batch["old_logp"]; returns = batch["returns"]; adv = batch["advantages"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    N = obs.shape[0]
    idx = np.arange(N)
    last = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}
    for _ in range(cfg.epochs):
        np.random.shuffle(idx)
        for start in range(0, N, cfg.minibatch):
            mb = idx[start:start + cfg.minibatch]
            mb_t = torch.as_tensor(mb, dtype=torch.long)
            logp, entropy, values = model.evaluate_actions(
                obs[mb_t], masks[mb_t], actions[mb_t])
            ratio = torch.exp(logp - old_logp[mb_t])
            a = adv[mb_t]
            surr1 = ratio * a
            surr2 = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = 0.5 * (values - returns[mb_t]).pow(2).mean()
            ent = entropy.mean()
            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * ent

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = (old_logp[mb_t] - logp).mean().item()
            last = {"policy_loss": float(policy_loss.item()),
                    "value_loss": float(value_loss.item()),
                    "entropy": float(ent.item()),
                    "approx_kl": float(approx_kl)}
    return last
