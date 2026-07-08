"""Self-play PPO training entry point.

    python -m ai.train --iters 60 --players 6
    python -m ai.train --smoke          # quick sanity run

Every seat is controlled by the same network, so the agents genuinely learn by
playing against themselves ("지들끼리"). Progress is tracked by periodically
evaluating the current policy against fixed baselines (random / calling-station /
tight-heuristic) and against a frozen earlier snapshot of itself.
"""
from __future__ import annotations

import argparse
import copy
import os
import random
import time

import numpy as np
import torch

from poker import env
from .model import ActorCritic, save_model
from .ppo import PPOConfig, collect_rollout, ppo_update
from .agents import PolicyAgent, RandomAgent, CallAgent, TightAgent, play_match

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


def eval_vs(model, opponent, cfg, hands, seed):
    """bb/100 for the trained policy (seat 0) vs a table of `opponent` agents."""
    hero = PolicyAgent(model, deterministic=False)
    agents = [hero] + [opponent for _ in range(cfg.num_players - 1)]
    results = play_match(agents, cfg.num_players, hands,
                         cfg.starting_stack, cfg.small_blind, cfg.big_blind, seed=seed)
    return results[0]


def eval_vs_model(model, other_model, cfg, hands, seed):
    """bb/100 for `model` (seat 0) vs a table filled with `other_model`."""
    hero = PolicyAgent(model, deterministic=False)
    opp = PolicyAgent(other_model, deterministic=False)
    agents = [hero] + [opp for _ in range(cfg.num_players - 1)]
    results = play_match(agents, cfg.num_players, hands,
                         cfg.starting_stack, cfg.small_blind, cfg.big_blind, seed=seed)
    return results[0]


def train(cfg: PPOConfig, iters: int, seed: int, eval_every: int,
          eval_hands: int, out_dir: str):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    os.makedirs(out_dir, exist_ok=True)
    snap_dir = os.path.join(out_dir, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)

    rng = random.Random(seed)
    model = ActorCritic(env.OBS_DIM, env.NUM_ACTIONS)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    # Frozen snapshot of the initial (untrained) policy, to measure self-play gains.
    initial = copy.deepcopy(model)

    print(f"Training self-play PPO | players={cfg.num_players} "
          f"stack={cfg.starting_stack} blinds={cfg.small_blind}/{cfg.big_blind}")
    print(f"obs_dim={env.OBS_DIM} actions={env.NUM_ACTIONS} "
          f"steps/iter={cfg.steps_per_iter}\n")

    baselines = {"random": RandomAgent(random.Random(1)),
                 "call": CallAgent(),
                 "tight": TightAgent(random.Random(2))}

    t0 = time.time()
    total_hands = 0
    for it in range(1, iters + 1):
        model.train()
        batch, roll = collect_rollout(model, cfg, rng)
        total_hands += roll["hands"]
        stats = ppo_update(model, optimizer, batch, cfg)

        line = (f"iter {it:3d} | hands {total_hands:7d} | "
                f"R/hand {roll['avg_reward']*cfg.reward_scale/cfg.big_blind:+6.2f}bb | "
                f"ent {stats['entropy']:.3f} | vloss {stats['value_loss']:.4f} | "
                f"kl {stats['approx_kl']:+.4f}")
        if it % eval_every == 0 or it == iters:
            model.eval()
            vr = eval_vs(model, baselines["random"], cfg, eval_hands, seed + it)
            vc = eval_vs(model, baselines["call"], cfg, eval_hands, seed + it + 1)
            vt = eval_vs(model, baselines["tight"], cfg, eval_hands, seed + it + 2)
            vi = eval_vs_model(model, initial, cfg, eval_hands, seed + it + 3)
            line += (f"\n         eval bb/100 -> vs random {vr:+7.1f} | "
                     f"vs call {vc:+7.1f} | vs tight {vt:+7.1f} | vs initial {vi:+7.1f}")
            torch.save(copy.deepcopy(model).state_dict(),
                       os.path.join(snap_dir, f"iter_{it:03d}.pt"))
        print(line)

    dt = time.time() - t0
    out_path = os.path.join(out_dir, "latest.pt")
    save_model(model, out_path, meta={
        "num_players": cfg.num_players, "starting_stack": cfg.starting_stack,
        "small_blind": cfg.small_blind, "big_blind": cfg.big_blind,
        "iters": iters, "total_hands": total_hands,
    })
    print(f"\nDone in {dt:.1f}s ({total_hands} hands). Saved -> {out_path}")
    return model


def main():
    ap = argparse.ArgumentParser(description="Self-play PPO poker trainer")
    ap.add_argument("--players", type=int, default=6)
    ap.add_argument("--stack", type=int, default=200)
    ap.add_argument("--sb", type=int, default=1)
    ap.add_argument("--bb", type=int, default=2)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--steps", type=int, default=8192)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-hands", type=int, default=1500)
    ap.add_argument("--out", type=str, default=MODELS_DIR)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny fast run to validate the learning pipeline")
    args = ap.parse_args()

    if args.smoke:
        args.iters, args.steps, args.eval_every, args.eval_hands = 8, 2048, 2, 600

    cfg = PPOConfig(
        num_players=args.players, starting_stack=args.stack,
        small_blind=args.sb, big_blind=args.bb,
        steps_per_iter=args.steps, epochs=args.epochs, minibatch=args.minibatch,
        lr=args.lr, ent_coef=args.ent,
    )
    train(cfg, args.iters, args.seed, args.eval_every, args.eval_hands, args.out)


if __name__ == "__main__":
    main()
