"""
MAPPO rollout buffer with GAE-lambda advantage computation.

Design
------
The buffer has two storage strategies:

1. **Graph observations** — Python list structure
   ``graph_data[a][t]`` = list of N ``PyG Data`` objects (one per env).
   Graphs are variable-size (N nodes varies episode to episode), so we
   cannot pre-allocate fixed tensors.  PyG's ``Batch.from_data_list``
   handles batching at PPO update time.

2. **Scalar quantities** — pre-allocated CPU tensors
   actions, log_probs, rewards, dones, values: shape (T, N, A) or (T, N).
   Pre-allocation avoids repeated memory allocations during rollout.

Hybrid layout  (T=rollout_len, N=n_envs, A=n_agents, H=hidden_dim)
    graph_data[a][t]  list[N]  PyG Data   — variable-size obs
    actions           (T,N,A)  long
    log_probs         (T,N,A)  float32    — log π(a|s) at collection time
    rewards           (T,N,A)  float32    — per-agent rewards
    dones             (T,N)    float32    — 1.0 at episode boundary
    values            (T,N)    float32    — denormalised critic outputs (for GAE)
    actor_hiddens  list[A] of (N,H) | None  — GRU states at rollout START
    critic_hidden  (N,H) | None

GAE outputs (written by compute_gae, read by batches)
    advantages  (T,N)  float32
    returns     (T,N)  float32

Usage
-----
    buf.reset(actor_hiddens, critic_hidden)   # snapshot GRU states
    for t in range(T):
        buf.add(graph_data, actions, log_probs, rewards, dones, values)
    buf.compute_gae(last_values)
    for minibatch in buf.batches(n_minibatches):
        # PPO update
"""
from __future__ import annotations

import torch
from parameter import N_AGENTS
from model.model import HIDDEN_DIM


class RolloutBuffer:
    """
    Pre-allocated scalar storage + list-based graph storage for one MAPPO rollout.

    Workflow
    --------
    1. reset(actor_hiddens, critic_hidden)  — snapshot RNN states, clear lists
    2. add(...)                             — called T times during collection
    3. compute_gae(last_values)             — fills advantages and returns
    4. batches(n_minibatches)               — yields mini-batches for PPO update
    """

    def __init__(
        self,
        rollout_len: int,
        n_envs:      int,
        n_agents:    int = N_AGENTS,
        hidden_dim:  int = HIDDEN_DIM,
    ):
        self.T = rollout_len
        self.N = n_envs
        self.A = n_agents
        self.H = hidden_dim
        self._ptr = 0

        T, N, A = self.T, self.N, self.A

        # -- variable-size graph observations (lists of PyG Data) -------------
        # graph_data[a][t] = list of N Data objects
        self.graph_data: list[list[list]] = [
            [None] * T for _ in range(A)
        ]

        # -- scalar buffers ----------------------------------------------------
        self.actions   = torch.zeros(T, N, A, dtype=torch.long)
        self.log_probs = torch.zeros(T, N, A)
        self.rewards   = torch.zeros(T, N, A)
        self.dones     = torch.zeros(T, N)
        self.values    = torch.zeros(T, N)

        # -- initial RNN hidden states -----------------------------------------
        self.actor_hiddens: list[torch.Tensor | None] = [None] * A
        self.critic_hidden: torch.Tensor | None       = None

        # -- GAE outputs -------------------------------------------------------
        self.advantages = torch.zeros(T, N)
        self.returns    = torch.zeros(T, N)

    # ------------------------------------------------------------------
    def reset(
        self,
        actor_hiddens: list[torch.Tensor | None],
        critic_hidden: torch.Tensor | None,
    ) -> None:
        """Snapshot initial RNN states and reset the write pointer."""
        self._ptr = 0
        self.actor_hiddens = [
            h.detach().clone() if h is not None else None
            for h in actor_hiddens
        ]
        self.critic_hidden = (
            critic_hidden.detach().clone() if critic_hidden is not None else None
        )

    # ------------------------------------------------------------------
    def add(
        self,
        graph_data_list: list[list],   # A lists, each containing N PyG Data
        actions:         torch.Tensor, # (N, A)
        log_probs:       torch.Tensor, # (N, A)
        rewards:         torch.Tensor, # (N, A)
        dones:           torch.Tensor, # (N,)
        values:          torch.Tensor, # (N,)
    ) -> None:
        """Store one timestep from all N environments."""
        t = self._ptr
        assert t < self.T, "Buffer full — call reset() before adding more steps."

        for a, data_list in enumerate(graph_data_list):
            # data_list: list of N PyG Data objects for agent a at time t
            self.graph_data[a][t] = data_list

        self.actions[t]   = actions
        self.log_probs[t] = log_probs
        self.rewards[t]   = rewards
        self.dones[t]     = dones.float()
        self.values[t]    = values

        self._ptr += 1

    # ------------------------------------------------------------------
    def compute_gae(
        self,
        last_values: torch.Tensor,  # (N,) denormalized
        gamma: float = 0.99,
        lam:   float = 0.95,
    ) -> None:
        """
        Compute GAE-λ advantages and discounted returns in-place.

        Rewards are averaged across agents (team_rewards) to produce a scalar
        per (t, env) — consistent with the centralised Critic's scalar V(s).

        GAE-λ formula (reverse pass):
            δ_t  = r_t + γ · V(s_{t+1}) · (1 - done_t) - V(s_t)
            A_t  = δ_t + γ · λ · (1 - done_t) · A_{t+1}
            R_t  = A_t + V(s_t)                  (used as critic target)

        ``self.values`` must contain DENORMALISED critic outputs (real scale).
        ``last_values`` is the bootstrap value for the step after the rollout.
        """
        assert self._ptr == self.T, "Collect T steps before calling compute_gae()."

        team_rewards = self.rewards.mean(dim=-1)   # (T, N)
        gae = torch.zeros(self.N)

        for t in reversed(range(self.T)):
            nonterminal = 1.0 - self.dones[t]
            next_val    = last_values if t == self.T - 1 else self.values[t + 1]
            delta = team_rewards[t] + gamma * next_val * nonterminal - self.values[t]
            gae   = delta + gamma * lam * nonterminal * gae
            self.advantages[t] = gae

        self.returns = self.advantages + self.values   # (T, N)

    # ------------------------------------------------------------------
    def batches(self, n_minibatches: int = 1):
        """
        Yield mini-batches for one PPO epoch.

        Env indices are randomly permuted, then split into n_minibatches groups.
        Each group retains the FULL T-step time dimension — required for TBPTT
        re-rolling of the GRU (the driver re-runs the GRU from the initial
        hidden state, so it needs the full temporal sequence).

        Advantages are normalised across the FULL buffer before any split, then
        the same normalised values are used in all mini-batches.

        MAPPO recommendation: n_minibatches=1 (no split) for best stability.

        Yields a dict
        -------------
        graph_data    : list[A] of list[T] of list[b] PyG Data
        actions       : (T, b, A)  long
        log_probs_old : (T, b, A)  float32
        advantages    : (T, b)     float32 — normalised
        returns       : (T, b)     float32
        actor_hiddens : list[A] of (b, H) | None
        critic_hidden : (b, H) | None
        """
        assert self._ptr == self.T, "Call compute_gae() before iterating batches()."

        adv      = self.advantages
        norm_adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        for idx in torch.chunk(torch.randperm(self.N), n_minibatches):
            idx_list = idx.tolist()
            b        = len(idx_list)

            # Slice graph data: graph_data[a][t] = [Data_n for n in idx_list]
            sliced_graphs = [
                [
                    [self.graph_data[a][t][n] for n in idx_list]
                    for t in range(self.T)
                ]
                for a in range(self.A)
            ]

            yield {
                "graph_data":    sliced_graphs,
                "actions":       self.actions[:, idx],
                "log_probs_old": self.log_probs[:, idx],
                "advantages":    norm_adv[:, idx],
                "returns":       self.returns[:, idx],
                "actor_hiddens": [
                    h[idx] if h is not None else None
                    for h in self.actor_hiddens
                ],
                "critic_hidden": (
                    self.critic_hidden[idx]
                    if self.critic_hidden is not None else None
                ),
            }