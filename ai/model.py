"""Actor-critic network shared by all self-play seats."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

NEG_INF = -1e9


def _orthogonal(layer: nn.Linear, gain: float = np.sqrt(2)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCritic(nn.Module):
    """MLP trunk with a policy head (masked logits) and a value head."""

    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.trunk = nn.Sequential(
            _orthogonal(nn.Linear(obs_dim, hidden)),
            nn.ReLU(),
            _orthogonal(nn.Linear(hidden, hidden)),
            nn.ReLU(),
        )
        self.policy_head = _orthogonal(nn.Linear(hidden, num_actions), gain=0.01)
        self.value_head = _orthogonal(nn.Linear(hidden, 1), gain=1.0)

    def forward(self, obs: torch.Tensor):
        h = self.trunk(obs)
        return self.policy_head(h), self.value_head(h).squeeze(-1)

    @staticmethod
    def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Set illegal-action logits to a large negative number."""
        return torch.where(mask, logits, torch.full_like(logits, NEG_INF))

    def act(self, obs_np: np.ndarray, mask_np: np.ndarray, deterministic: bool = False):
        """Single-state action selection. Returns (action, logprob, value)."""
        with torch.no_grad():
            obs = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
            mask = torch.as_tensor(mask_np, dtype=torch.bool).unsqueeze(0)
            logits, value = self.forward(obs)
            logits = self.masked_logits(logits, mask)
            dist = torch.distributions.Categorical(logits=logits)
            if deterministic:
                action = torch.argmax(logits, dim=-1)
            else:
                action = dist.sample()
            logp = dist.log_prob(action)
        return int(action.item()), float(logp.item()), float(value.item())

    def evaluate_actions(self, obs: torch.Tensor, mask: torch.Tensor, actions: torch.Tensor):
        """Batched: returns (logprobs, entropy, values) for PPO updates."""
        logits, values = self.forward(obs)
        logits = self.masked_logits(logits, mask)
        dist = torch.distributions.Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), values


def save_model(model: ActorCritic, path: str, meta: dict | None = None) -> None:
    torch.save({
        "state_dict": model.state_dict(),
        "obs_dim": model.obs_dim,
        "num_actions": model.num_actions,
        "hidden": model.trunk[0].out_features,
        "meta": meta or {},
    }, path)


def load_model(path: str, map_location="cpu") -> ActorCritic:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = ActorCritic(ckpt["obs_dim"], ckpt["num_actions"], ckpt.get("hidden", 256))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
