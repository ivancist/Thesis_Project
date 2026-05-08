"""
Running mean/std normaliser for Critic value targets (MAPPO Recommendation #1).

Why normalise?
--------------
Exploration rewards are tiny fractions (≈ 0.001–0.01 per step).  After
discounting with γ=0.99 over T=128 steps, returns can span several orders of
magnitude depending on map size and policy quality.  A Critic trained on raw
returns suffers from gradient scale issues.  Normalising keeps targets in
approximately N(0,1), stabilising training.

How it fits in the pipeline
----------------------------
                  Critic output: V_norm(s)  ∈ ~N(0,1)
                         ↓
    denormalize()  →  V_real(s)  ← used for GAE δ and bootstrap
                         ↓
    compute_gae()  →  R_real (returns)
                         ↓
    normalize()    →  R_norm  ← MSE target for the Critic loss

The stats (mean, var) are updated online via Welford's algorithm — O(1)
memory and O(1) time per batch, numerically stable.
"""
from __future__ import annotations
import numpy as np
import torch


class ValueNormalizer:
    """
    Online mean/variance estimator via Welford's algorithm.

    State is kept as Python floats — no device-transfer issues between CPU
    buffer and CUDA model.  Tensors are accepted as input (auto-moved to CPU
    for stats update) and returned as output (same device as input).

    The small prior ``count = 1e-4`` avoids division by zero on the first
    batch and provides a soft shrinkage toward mean=0, var=1 at initialisation.
    """

    def __init__(self, epsilon: float = 1e-8):
        self.mean    = 0.0
        self.var     = 1.0
        self.count   = 1e-4   # small prior avoids div-by-zero at start
        self.epsilon = epsilon

    # ------------------------------------------------------------------
    def update(self, x: torch.Tensor) -> None:
        """Update running statistics from a batch of return values."""
        batch      = x.detach().cpu().numpy().ravel()
        batch_mean = float(batch.mean())
        batch_var  = float(batch.var())
        batch_n    = batch.size

        total  = self.count + batch_n
        delta  = batch_mean - self.mean
        self.mean  = self.mean + delta * batch_n / total
        m_a    = self.var   * self.count
        m_b    = batch_var  * batch_n
        self.var   = (m_a + m_b + delta ** 2 * self.count * batch_n / total) / total
        self.count = total

    # ------------------------------------------------------------------
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize x with current statistics (updates stats first)."""
        self.update(x)
        return (x - self.mean) / (self.var ** 0.5 + self.epsilon)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """Reverse normalization (critic output → real-scale value)."""
        return x * (self.var ** 0.5 + self.epsilon) + self.mean