# TOM — Theory of Mind Multi-Robot Exploration

Multi-robot 2D exploration using **MAPPO** (Multi-Agent PPO) with a **Spatio-Temporal Graph Transformer** policy.  
Each robot builds its own belief map and navigation graph; a centralized critic coordinates training.

> **Status:** GAT-based MAPPO baseline operational (cooperative team reward, guidepost feature, heapq pathfinding). Theory of Mind module (belief sharing at rendezvous) in progress.  
> **Full architecture doc:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

---

## Environment

Robots explore unknown 2D maps using LiDAR sensing. Each robot maintains a local belief map and a graph of exploration nodes. The policy selects which neighboring node to move to at each step.

| | |
|---|---|
| Action space | `Discrete(K=8)` — pick one of up to 8 neighboring graph nodes |
| Observation | PyG Data — full exploration graph (variable N nodes, edge list, **7D** node features) |
| Reward | **team** fraction of new free cells in the union of all beliefs (cooperative) |

**Random policy (environment test):**

![Environment demo](docs/env_demo.gif)

---

## Architecture — ST-GT v3 (GAT + GRU)

The spatial encoder is a **Graph Attention Network (GAT)** over the full exploration graph.  
No fixed-size padding: the graph has **N variable nodes** and E directed edges.

```
Node feature vector  (NODE_INPUT_DIM = 7)
    [x_rel, y_rel, utility_norm, visited, last_visit_norm, prob_occupied, guidepost]
    guidepost = 1 if the node lies on the A* path to the nearest reachable frontier
                (MARVEL-style global guidance when no frontier is locally visible)

Observation per agent (per step)
    PyG Data
        x                (N, 7)     — node features, coords relative to current node
        edge_index       (2, E)     — directed adjacency list
        curr_idx         scalar     — index of the agent's current node
        curr_nbr_indices (8,)       — neighbour indices in x (-1 = padding)
        curr_nbr_mask    (8,)       — True = padding slot

GraphEncoder  (shared Actor / Critic)
    input_proj   Linear(7 → 128)
    2 × GATConv(128 → 128, heads=4)  with residual + LayerNorm
    → per-node embeddings (N, 128)
    → curr_emb (128,)  +  nbr_embs (8, 128)  extracted by index

    Layer 1: each node aggregates its own K neighbours       → 1-hop
    Layer 2: neighbours already carry their neighbours' info → 2-hop
    Complexity: O(N · K)  vs  O(N²) for dense attention

TemporalGRU
    GRUCell(128 → 128)   accumulates global context across episode steps

PointerHead
    dot-product attention: query = GRU output, keys = 8 neighbour embeddings
    → logits (8,)

Actor   GraphEncoder + GRU + PointerHead → Categorical(K=8)
Critic  GraphEncoder (shared) + GRU + MLP → scalar value
        Critic input = all agents' curr_emb concatenated  (true CTDE)
```

**MAPPO paper recommendations applied:**
1. Value normalisation — running mean/std on returns (`ValueNormalizer`)
2. Global features in Critic — all agents' embeddings concatenated
3. No mini-batches, ≤10 epochs — `n_minibatches=1` by default
4. `clip_eps = 0.2`
5. Large batch — `n_envs=8` by default (`batch = n_envs × rollout_len = 1024`)

---

## Trained policy

GIFs below show how the joint exploration behaviour evolves across training milestones
(same random map, same seed for all four runs).  Generated automatically by `evaluate.py`.

<table>
  <tr>
    <td align="center"><b>25 % training</b><br><img src="docs/eval_ckpt_025.gif" width="340"/></td>
    <td align="center"><b>50 % training</b><br><img src="docs/eval_ckpt_050.gif" width="340"/></td>
  </tr>
  <tr>
    <td align="center"><b>75 % training</b><br><img src="docs/eval_ckpt_075.gif" width="340"/></td>
    <td align="center"><b>100 % training</b><br><img src="docs/eval_ckpt_100.gif" width="340"/></td>
  </tr>
</table>

---

## Setup

**Requirements:** Docker + NVIDIA Container Toolkit (for GPU).

```bash
# Build image and enter container (GPU)
./run.sh --build --gpu

# CPU only
./run.sh --build
```

---

## Usage

### Train
```bash
# Default: shared weights, 8 parallel envs, 10M steps, CUDA
python train.py

# Explicitly set number of steps and envs
python train.py --n-envs 8 --total-steps 5_000_000 --device cuda

# Independent per-agent weights instead of shared
python train.py --shared-weights False --run-name separate_test

# Disable mixed-precision (AMP) or change truncated-BPTT chunk length
python train.py --no-amp --tbptt-steps 32

# Resume from a checkpoint
python train.py --resume checkpoints/shared_n8_T128/ckpt_050.pt
```

### Monitor training (TensorBoard)
Open a terminal **outside** the container:
```bash
tensorboard --logdir /path/to/TOM/runs/
# then open http://localhost:6006
```

### Evaluate — run mode (4 milestones, same map)
```bash
# Latest run, GIFs saved to docs/ by default
python scripts/evaluate.py

# Specific run name
python scripts/evaluate.py --run shared_n8_T128

# Greedy (argmax) policy, no GIFs, GPU
python scripts/evaluate.py --run shared_n8_T128 --greedy --no-gif --device cuda

# Custom GIF directory and frame rate
python scripts/evaluate.py --gif-dir my_gifs --gif-fps 10

# Fix the random seed and map directory
python scripts/evaluate.py --seed 42 --map-dir maps
```

### Evaluate — single-checkpoint mode
```bash
# 5 episodes, stochastic policy (default)
python scripts/evaluate.py --checkpoint checkpoints/shared_n8_T128/ckpt_100.pt

# 10 episodes, greedy, save GIFs, run on GPU
python scripts/evaluate.py \
    --checkpoint checkpoints/shared_n8_T128/ckpt_100.pt \
    --n-episodes 10 --greedy --gif --gif-dir gifs_eval --device cuda
```

---

## Project structure

```
TOM/
├── train.py                  # training entry point
├── parameter.py              # all global constants
├── Dockerfile / run.sh       # reproducible environment
│
├── model/
│   └── model.py              # ST-GT v3: GraphEncoder (GAT), Actor, Critic
│
├── training/
│   ├── agent.py              # Actor wrapper (manages GRU hidden state)
│   ├── buffer.py             # MAPPO rollout buffer + GAE-λ (hybrid: tensors + PyG lists)
│   ├── value_normalizer.py   # running mean/std value normalisation
│   └── driver.py             # MAPPODriver training loop
│
├── utils/
│   ├── env.py                # TOMEnv (PettingZoo ParallelEnv)
│   ├── node_manager.py       # per-agent exploration graph
│   ├── sensor.py             # LiDAR simulation
│   ├── utils.py              # map utilities, collision check, frontiers
│   └── quads.py              # QuadTree spatial index
│
├── scripts/
│   ├── evaluate.py           # eval CLI + GIF rendering
│   └── test_env.py           # visual environment sanity check
│
├── maps/                     # 4000 training maps (.png)
└── docs/                     # demo GIFs, architecture notes
```

---

## Key hyper-parameters

| Parameter | Default | Notes |
|---|---|---|
| `n_envs` | 8 | parallel environments |
| `rollout_len` | 128 | steps per PPO update |
| `k_epochs` | 4 | PPO epochs per update |
| `tbptt_steps` | 16 | truncated BPTT chunk length |
| `shared_weights` | True | share Actor across agents |
| `K_SIZE` | 8 | neighbour slots — also the action space size |
| `N_GRAPH_LAYERS` | 2 | GAT layers in GraphEncoder (= max hop distance) |
| `N_GRAPH_HEADS` | 4 | attention heads per GATConv layer |
| `HIDDEN_DIM` | 128 | GRU / GAT hidden width |
| `n_minibatches` | 1 | mini-batches per epoch (MAPPO rec: no split) |