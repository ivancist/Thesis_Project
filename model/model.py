"""
ST-GT v3 — Spatio-Temporal Graph Attention policy for TOM exploration.

Architecture overview
---------------------

                     PyG Batch (N_total nodes, directed edges)
                              ↓
            ┌─────────────────────────────────┐
            │         GraphEncoder            │
            │  Linear(7 → 128)                │
            │  GATConv(128→128, heads=4) × 2  │  ← sparse, O(N·K) per layer
            │  residual + LayerNorm per layer │
            └──────────┬──────────────────────┘
                       │  curr_emb (B, 128)  +  nbr_embs (B, K, 128)
                       ↓
            ┌──────────────────────┐
            │  GRUCell(128 → 128)  │  ← temporal context across episode steps
            └──────────┬───────────┘
                       │  hidden (B, 128)
                       ↓
            ┌──────────────────────┐
            │    PointerHead       │  ← dot-product attention over K neighbours
            └──────────┬───────────┘
                       │  logits (B, K=8)
                       ↓
                 Categorical → action

Actor   (decentralised):  GraphEncoder + GRU + PointerHead
Critic  (centralised):    GraphEncoder (shared) + GRU + MLP head
                          Input = all agents' curr_embs concatenated  (CTDE)

Key design choices
------------------
- GATConv over fixed-size dense attention: O(N·K) vs O(N²), no padding needed.
- Shared GraphEncoder weights between Actor and Critic: joint training signal
  on the node representations accelerates feature learning.
- GRU hidden state is owned by the CALLER (Agent wrapper or driver), allowing
  proper reset at episode boundaries and TBPTT during PPO updates.
- PointerHead (Vinyals 2015): the model "points" to a neighbour rather than
  projecting into a fixed action embedding, which naturally handles variable K.
"""

import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.nn import GATConv

from parameter import NODE_INPUT_DIM, K_SIZE, N_AGENTS

# -- model hyper-parameters ---------------------------------------------------
HIDDEN_DIM     = 128
N_GRAPH_LAYERS = 2
N_GRAPH_HEADS  = 4     # attention heads in GATConv (HIDDEN_DIM must be divisible)
DROPOUT        = 0.0


# -----------------------------------------------------------------------------
# Graph encoder — variable-size, multi-hop via GATConv stacking
# -----------------------------------------------------------------------------

class GraphEncoder(nn.Module):
    """
    Shared spatial encoder for both Actor and Critic.

    Runs L GATConv layers on the full exploration graph, then extracts
    the embedding of the agent's current node and its K neighbours.

    Layer stacking gives multi-hop propagation:
        layer 1 → each node sees its 1-hop neighbours
        layer 2 → each node sees neighbours-of-neighbours (2-hop)
    With L=2 and K=8, the receptive field covers a significant local region.

    Extraction is fully vectorised via PyG's ``batch.ptr`` (no Python loop):
        curr_global[i] = ptr[i] + curr_idx[i]        → global index in h
        nbr_global[i,k] = ptr[i] + nbr_local[i,k]   → global index in h

    Parameters
    ----------
    in_dim   : input feature dimension (NODE_INPUT_DIM = 7)
    hidden   : embedding dimension (HIDDEN_DIM = 128)
    n_layers : number of GATConv layers (N_GRAPH_LAYERS = 2)
    n_heads  : attention heads per layer (N_GRAPH_HEADS = 4)
    dropout  : dropout inside GATConv

    Returns  (from forward)
    -------
    curr_emb : (B, H)      embedding of the agent's current node
    nbr_embs : (B, K, H)   embeddings of K neighbours (zero-padded)
    nbr_mask : (B, K) bool True = padding slot (no neighbour exists)
    """

    def __init__(
        self,
        in_dim:   int   = NODE_INPUT_DIM,
        hidden:   int   = HIDDEN_DIM,
        n_layers: int   = N_GRAPH_LAYERS,
        n_heads:  int   = N_GRAPH_HEADS,
        dropout:  float = DROPOUT,
    ):
        super().__init__()
        assert hidden % n_heads == 0, \
            f"HIDDEN_DIM ({hidden}) must be divisible by N_GRAPH_HEADS ({n_heads})"

        self.hidden_dim  = hidden
        self.input_proj  = nn.Linear(in_dim, hidden)
        self.gat_layers  = nn.ModuleList([
            GATConv(
                hidden,
                hidden // n_heads,
                heads=n_heads,
                dropout=dropout,
                concat=True,        # output = n_heads × (hidden // n_heads) = hidden
                add_self_loops=True,
            )
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_layers)])

    def _encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Run all GAT layers on the full (batched) node set."""
        h = self.input_proj(x)                        # (N_total, H)
        for gat, norm in zip(self.gat_layers, self.norms):
            h = norm(h + gat(h, edge_index))          # residual + LayerNorm
        return h                                       # (N_total, H)

    def forward(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        batch : PyG Batch created by Batch.from_data_list(...)
            x                 (N_total, D)
            edge_index        (2, E)
            curr_idx          (B,) long   — local node index per graph
            curr_nbr_indices  (B*K,) long — K neighbour indices per graph, -1=pad
            curr_nbr_mask     (B*K,) bool — True = padding
        """
        h = self._encode(batch.x.float(), batch.edge_index)  # (N_total, H)
        B = batch.num_graphs

        # --- vectorised extraction (no Python loop over B) -------------------

        # Current-node global indices: ptr[i] + local_idx[i]
        curr_global = batch.ptr[:-1] + batch.curr_idx          # (B,)
        curr_emb    = h[curr_global]                            # (B, H)

        # Neighbour global indices: ptr[i] + local_nbr_idx[i, k]
        nbr_local = batch.curr_nbr_indices.view(B, K_SIZE)     # (B, K)
        nbr_mask  = batch.curr_nbr_mask.view(B, K_SIZE).bool() # (B, K)
        # Clamp -1 padding entries to 0 (arbitrary valid index); masked out below
        nbr_global = batch.ptr[:-1].unsqueeze(1) + nbr_local.clamp(min=0)  # (B, K)
        nbr_embs   = h[nbr_global]                              # (B, K, H)
        nbr_embs   = nbr_embs.masked_fill(nbr_mask.unsqueeze(-1), 0.0)

        return curr_emb, nbr_embs, nbr_mask


# -----------------------------------------------------------------------------
# Pointer head
# -----------------------------------------------------------------------------

class PointerHead(nn.Module):
    """
    Pointer Network attention head (Vinyals et al., 2015).

    Computes a single attention score between the GRU context (query) and
    each of the K neighbour embeddings (keys).  Invalid/padding slots are
    masked to -inf so they receive zero probability after Categorical.

    This is preferable to a fixed MLP over a concatenated action embedding
    because it naturally handles variable K and explicitly compares the
    "intent" (query) with candidate destinations (keys).
    """

    def __init__(self, hidden: int = HIDDEN_DIM):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.scale  = hidden ** 0.5

    def forward(
        self,
        query: torch.Tensor,  # (B, H)
        keys:  torch.Tensor,  # (B, K, H)
        mask:  torch.Tensor,  # (B, K) bool — True = invalid
    ) -> torch.Tensor:
        q      = self.q_proj(query).unsqueeze(1)       # (B, 1, H)
        k      = self.k_proj(keys)                      # (B, K, H)
        scores = (q * k).sum(-1) / self.scale           # (B, K)
        return scores.masked_fill(mask, float("-inf"))  # (B, K)


# -----------------------------------------------------------------------------
# Actor  (decentralised execution)
# -----------------------------------------------------------------------------

class Actor(nn.Module):
    """
    Decentralised per-agent policy network.

    The Actor is used at inference time (decentralised execution): each robot
    runs its own Actor with its own observation — no communication needed.

    Forward pass
    ------------
    1. GraphEncoder  → curr_emb (B, H),  nbr_embs (B, K, H),  nbr_mask (B, K)
    2. GRUCell(curr_emb, hidden) → new_hidden (B, H)
       The GRU integrates temporal context across episode steps.
    3. PointerHead(new_hidden, nbr_embs, nbr_mask) → logits (B, K)

    GRU hidden state ownership
    --------------------------
    The caller is responsible for managing ``hidden`` between steps:
        hidden = None                              # episode start → zero-init
        logits, hidden = actor(batch, hidden)      # every step
        # At episode boundary: zero out hidden[env_idx] or pass hidden=None
    During PPO re-rolling, TBPTT detaches hidden at chunk boundaries.
    """

    def __init__(self, hidden: int = HIDDEN_DIM, dropout: float = DROPOUT):
        super().__init__()
        self.spatial = GraphEncoder(hidden=hidden, dropout=dropout)
        self.gru     = nn.GRUCell(hidden, hidden)
        self.pointer = PointerHead(hidden)

    def forward(
        self,
        batch:  Batch,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        batch  : PyG Batch (Batch.from_data_list of B graphs)
        hidden : (B, H) GRU hidden state, None → zero-initialised

        Returns
        -------
        logits : (B, K_SIZE)
        hidden : (B, H)
        """
        curr_emb, nbr_embs, nbr_mask = self.spatial(batch)

        if hidden is None:
            hidden = curr_emb.new_zeros(curr_emb.size(0), curr_emb.size(1))
        hidden = self.gru(curr_emb, hidden)

        logits = self.pointer(hidden, nbr_embs, nbr_mask)
        return logits, hidden

    @torch.no_grad()
    def act(
        self,
        batch:  Batch,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample an action for rollout collection (no grad)."""
        logits, hidden = self.forward(batch, hidden)
        dist   = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), hidden


# -----------------------------------------------------------------------------
# Critic  (centralised training — CTDE)
# -----------------------------------------------------------------------------

class Critic(nn.Module):
    """
    Centralised value network — Centralised Training, Decentralised Execution.

    Used ONLY during training (never at inference).  Sees all agents'
    observations simultaneously, which allows it to estimate the true joint
    state value V(s_global) and produce better advantage estimates for PPO.

    Architecture
    ------------
    1. Run shared GraphEncoder on each agent's PyG Batch independently
       → curr_emb_i (B, H) for each agent i
    2. Concatenate all embeddings: joint = cat([curr_emb_0, curr_emb_1, ...], -1)
       → joint (B, N_AGENTS × H)
    3. GRUCell(joint, hidden) → hidden (B, H)
    4. MLP head: Linear(H → H/2) → GELU → Linear(H/2 → 1) → V(s) (B, 1)

    The GraphEncoder is SHARED with the Actor: both networks update the same
    GATConv weights, benefiting from both the policy and value loss signals.
    """

    def __init__(
        self,
        n_agents: int   = N_AGENTS,
        hidden:   int   = HIDDEN_DIM,
        dropout:  float = DROPOUT,
    ):
        super().__init__()
        self.spatial  = GraphEncoder(hidden=hidden, dropout=dropout)
        self.gru      = nn.GRUCell(hidden * n_agents, hidden)
        self.head     = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        self.n_agents = n_agents

    def forward(
        self,
        batches: list[Batch],          # one Batch per agent, each with B graphs
        hidden:  torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        batches : list of N_AGENTS PyG Batch objects — agent i's graph obs
        hidden  : (B, H) GRU hidden state

        Returns
        -------
        value  : (B, 1)
        hidden : (B, H)
        """
        embeddings = []
        for batch in batches:
            curr_emb, _, _ = self.spatial(batch)   # (B, H)
            embeddings.append(curr_emb)

        joint = torch.cat(embeddings, dim=-1)       # (B, N_AGENTS * H)

        if hidden is None:
            hidden = joint.new_zeros(joint.size(0), self.spatial.hidden_dim)
        hidden = self.gru(joint, hidden)
        value  = self.head(hidden)                  # (B, 1)
        return value, hidden


# -----------------------------------------------------------------------------
# Convenience helpers
# -----------------------------------------------------------------------------

def obs_to_pyg_batch(obs, device: torch.device | str = "cpu") -> Batch:
    """
    Wrap a single PyG Data object (from env._get_obs) into a B=1 Batch.
    Used by Agent (evaluate.py) for single-env inference.
    """
    return Batch.from_data_list([obs]).to(device)