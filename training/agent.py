"""
Agent — lightweight wrapper around Actor for single-env inference.

Used by ``scripts/evaluate.py`` for sequential episode evaluation.
NOT used during training (the driver manages GRU states directly for
batched multi-env rollout).

Responsibility: own the GRU hidden state for one agent in one environment
and expose a clean ``act(obs)`` interface that handles batching (B=1)
and hidden-state management transparently.
"""
from __future__ import annotations
import torch
from torch.distributions import Categorical
from torch_geometric.data import Data

from model.model import Actor, obs_to_pyg_batch


class Agent:
    """
    Wraps a single Actor instance and owns the GRU hidden state for one agent.

    Usage:
        agent = Agent(actor, device="cuda")
        agent.reset()                              # start of episode
        action, log_prob, entropy = agent.act(obs) # each step

    obs is a PyG Data object returned by env._get_obs().
    """

    def __init__(self, actor: Actor, device: torch.device | str = "cpu"):
        self.actor  = actor
        self.device = torch.device(device)
        self.hidden: torch.Tensor | None = None   # (1, HIDDEN_DIM)

    def reset(self) -> None:
        """Reset GRU hidden state at episode start."""
        self.hidden = None

    @torch.no_grad()
    def act(
        self,
        obs: Data,
        greedy: bool = False,
    ) -> tuple[int, float, float]:
        """
        Select an action for one environment step.

        Parameters
        ----------
        obs     : PyG Data object (single-agent, single-env)
        greedy  : if True, take argmax instead of sampling

        Returns
        -------
        action   : int
        log_prob : float
        entropy  : float
        """
        batch  = obs_to_pyg_batch(obs, self.device)               # B=1
        logits, self.hidden = self.actor(batch, self.hidden)       # (1,K), (1,H)
        dist   = Categorical(logits=logits)
        action = logits.argmax(-1) if greedy else dist.sample()    # (1,)
        return (
            action.item(),
            dist.log_prob(action).item(),
            dist.entropy().item(),
        )