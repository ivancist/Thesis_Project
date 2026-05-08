# TOM — Documentazione Architetturale

> **Versione:** post-refactoring GAT (commit `0151877` + `65426a5`) con fix e ottimizzazioni  
> **Algoritmo:** MAPPO (Multi-Agent PPO) con politica ST-GT (Spatio-Temporal Graph Transformer)  
> **Task:** Esplorazione multi-robot cooperativa in ambienti 2D sconosciuti

---

## 1. Panoramica del sistema

Due robot esplorano una mappa 2D sconosciuta usando sensori LiDAR simulati. Non comunicano direttamente — cooperano solo attraverso il **training centralizzato** (il Critic vede entrambi i robot), mentre l'esecuzione è **decentralizzata** (ogni Actor decide autonomamente).

```
                    ┌─────────────────────────────────────────┐
                    │              TOMEnv                      │
                    │                                          │
   PNG map ─────────▶  ground_truth  (H×W int32)             │
                    │                                          │
                    │  robot_0 ──── belief_0 ─── NodeManager_0│
                    │  robot_1 ──── belief_1 ─── NodeManager_1│
                    │                                          │
                    │  reward = Δ(union di tutte le beliefs)  │
                    └────────────┬────────────────────────────┘
                                 │ PyG Data (per agente)
                    ┌────────────▼────────────────────────────┐
                    │            ST-GT Policy                  │
                    │                                          │
                    │  GraphEncoder (GATConv × 2)             │
                    │       ↓  curr_emb (128,)                │
                    │  GRUCell (128 → 128)                    │
                    │       ↓  hidden (128,)                  │
                    │  PointerHead (dot-product attention)     │
                    │       ↓  logits (K=8,)                  │
                    │  Categorical → action (int 0-7)         │
                    └─────────────────────────────────────────┘
```

---

## 2. Costanti globali — `parameter.py`

Tutte le costanti del progetto sono centralizzate qui. **Cambiare un valore qui cambia tutto il sistema.**

| Costante | Valore | Significato |
|---|---|---|
| `FREE` | 255 | Valore cella libera nella mappa |
| `OCCUPIED` | 1 | Valore cella occupata (muro) |
| `UNKNOWN` | 127 | Cella non ancora esplorata |
| `CELL_SIZE` | 0.4 m | Risoluzione della mappa (metri per cella) |
| `NODE_RESOLUTION` | 4.0 m | Distanza tra nodi adiacenti del grafo |
| `FRONTIER_CELL_SIZE` | 0.8 m | Risoluzione per downsampling delle frontiere |
| `SENSOR_RANGE` | 10 m | Raggio del LiDAR simulato |
| `UTILITY_RANGE` | 9 m | Raggio di ricerca frontiere per nodo |
| `MIN_UTILITY` | 1 | Soglia minima: nodi con ≤1 frontiera = inattivi |
| `UPDATING_MAP_SIZE` | 56 m | Finestra locale aggiornata ad ogni step |
| `NUM_NODE_NEIGHBORS` | 3 | Lato della griglia di vicinato (3×3 = 8 vicini) |
| `K_SIZE` | 8 | Slot nell'action space (= 3²-1) |
| `NODE_PADDING_SIZE` | 360 | Riservato, non più usato nel modello GAT |
| `NODE_INPUT_DIM` | **7** | Dimensione del feature vector di ogni nodo |
| `N_AGENTS` | 2 | Numero di robot |
| `VELOCITY` | 1 | Celle per sub-step di simulazione |
| `MAX_EPISODE_STEP` | 128 | Step massimi prima di truncation |
| `NUM_SIM_STEPS` | 5 | Sub-step interpolati per rendering smooth |

### Feature vector dei nodi (NODE_INPUT_DIM = 7)

```
feature[0]  x_rel           posizione x relativa al nodo corrente, norm. per UPDATING_MAP_SIZE/2
feature[1]  y_rel           posizione y relativa al nodo corrente, norm. per UPDATING_MAP_SIZE/2
feature[2]  utility_norm    # frontiere visibili da questo nodo / max atteso (∈ [0,1])
feature[3]  visited         1.0 se l'agente ha visitato questo nodo, 0.0 altrimenti
feature[4]  last_visit_norm ultimo step di visita / step corrente (∈ [0,1])
feature[5]  prob_occupied   1.0 se un altro agente è attualmente in questo nodo, 0.0 altrimenti
feature[6]  guidepost       1.0 se il nodo si trova sul percorso A* verso la frontier più vicina
```

**Nota:** `feature[5]` è aggiornato in `get_graph_obs_pyg()` confrontando le posizioni degli altri agenti con i nodi del grafo. `feature[6]` (guidepost, ispirato a MARVEL) richiede Dijkstra + A* ad ogni observation call.

---

## 3. Sensore LiDAR — `utils/sensor.py`

```python
sensor_work(robot_position, sensor_range, robot_belief, ground_truth) → updated_belief
```

**Algoritmo (completamente vettorizzato con NumPy):**

1. Genera 720 raggi a 0.5° di risoluzione (copertura 360°)
2. Per ogni raggio, campiona R = `sensor_range/CELL_SIZE` = 25 punti in linea retta
3. Costruisce matrici `xs, ys` di dimensione `(720, 25)` con tutte le posizioni
4. Trova per ogni raggio il primo muro e il primo punto fuori mappa
5. Maschera le celle visibili e le aggiorna nella belief map

**Perché 720 e non 360?** Risoluzione a 0.5° evita artefatti a distanze maggiori dove i raggi a 1° lasciano gap.

**Invariante:** La belief map è aggiornata in-place. Le celle restano `UNKNOWN` finché non vengono illuminate da un raggio.

---

## 4. Grafo di esplorazione — `utils/node_manager.py`

Ogni agente ha il proprio `NodeManager`. I grafi **non sono mai condivisi** nel baseline MAPPO (la condivisione a rendezvous è la feature ToM da implementare).

### 4.1 Struttura del grafo

```
Nodi: posizionati su griglia allineata a NODE_RESOLUTION (4m)
      in spazio libero e connesso al robot
Archi: collegano nodi vicini su griglia 3×3 se il segmento è collision-free
Indice: QuadTree (O(log N) per insert/find/nearest)
```

**La griglia di nodi è allineata globalmente.** Tutti gli agenti piazzano nodi nelle stesse posizioni del mondo (multiple di 4.0 m), quindi i grafi convergono verso la stessa struttura man mano che l'esplorazione avanza.

### 4.2 Ciclo di vita di un nodo

```
robot esplora nuova zona
    → get_updating_node_coords() trova candidate grid positions
    → per ogni posizione:
        check_node_exist() → no  → add_node()   (crea con frontiere iniziali)
                           → sì  → update_observable_frontiers()  (ricalcola)
    → per nodi vicini al robot con need_update_neighbor=True:
        update_neighbor_nodes()  (stabilisce archi collision-free)
    → robot arriva al nodo:
        set_visited(current_time)
```

### 4.3 `update_graph()` — chiamato ogni step

```python
update_graph(robot_location, frontiers, updating_map_info, map_info, current_time)
```

1. Genera coordinate nodi nella finestra locale (`UPDATING_MAP_SIZE = 56m`)
2. Per ogni coordinata: crea o aggiorna il nodo corrispondente
3. Per i nodi vicini al robot: aggiorna i vicini (archi) se necessario
4. La `updating_map_info` è una sottofinestra della belief map centrata sul robot

### 4.4 `get_graph_obs_pyg()` — observation per il modello

```python
get_graph_obs_pyg(robot_location, other_locations, current_time)
→ (PyG Data, nbr_coords_world, nbr_mask)
```

**Struttura del PyG Data restituito:**

| Campo | Shape | Tipo | Contenuto |
|---|---|---|---|
| `x` | (N, 7) | float32 | Feature vector di tutti N nodi |
| `edge_index` | (2, E) | long | Archi (entrambe le direzioni) |
| `curr_idx` | scalar | long | Indice del nodo corrente in `x` |
| `curr_nbr_indices` | (K=8,) | long | Indici locali dei K vicini, -1=padding |
| `curr_nbr_mask` | (K=8,) | bool | True = slot di padding |

**Calcolo del guidepost (feature[6]):**
1. Dijkstra lazy (heapq) dal nodo corrente → distanze a tutti i nodi raggiungibili
2. Trova il nodo con `utility > 0` più vicino per distanza grafo
3. A* (heapq) dal corrente a quel nodo → path come set di coordinate
4. Tutti i nodi nel path ricevono `feature[6] = 1.0`

**Complessità:** O(E log V) per Dijkstra + O(E log V) per A* ≈ O(N·K · log N) per step.

### 4.5 Pathfinding

**Dijkstra** (lazy heapq, post-fix):
- Esplora solo nodi raggiungibili (lazy → non inizializza tutti i nodi)
- Chiavi: tuple `(float, float)` per hashing sicuro
- Usato per trovare la frontier più vicina

**A\*** (heapq, post-fix):
- Euristica: distanza euclidea al nodo destinazione
- Chiavi: tuple `(float, float)` — bug `nbr.tolist()` corretto
- `neighbor_list[1:]` — evita self-reference a index 0
- Usato per tracciare il path ottimale verso la frontier più vicina

---

## 5. Ambiente — `utils/env.py`

`TOMEnv` implementa `pettingzoo.ParallelEnv`.

### 5.1 Reset

```python
reset(seed, options, episode_index) → (obs_dict, infos)
```

1. Carica mappa PNG → binary map (FREE/OCCUPIED) con block_reduce
2. Inizializza beliefs a UNKNOWN
3. Cluster spawn: entrambi i robot in un raggio `spawn_radius=6` celle da un punto casuale
4. Scan LiDAR iniziale per ogni agente
5. Aggiornamento grafo iniziale
6. Calcola `_prev_union_explored` (unione delle beliefs iniziali)

**Caricamento mappa:** `block_reduce(raw, 2, np.min)` dimezza la risoluzione. La soglia di binarizzazione `raw > 150 OR (50 ≤ raw ≤ 80)` distingue pavimento da muro nelle mappe PNG tipiche.

### 5.2 Step

```python
step(actions: dict[agent → int]) → (obs, rewards, terminations, truncations, infos)
```

**Sequenza per ogni step:**

```
1. Ogni azione è un indice 0-7 nell'action space
2. Lookup coordinate mondo del vicino selezionato dalla _graph_cache
3. _follow_path(): interpolazione lineare da posizione corrente a nodo target
   └─ NUM_SIM_STEPS=5 sub-step, LiDAR ad ogni sub-step, stop su collisione
4. LiDAR finale alla posizione raggiunta
5. _update_agent_graph(): aggiorna grafo con nuove frontiere e nodi
6. Calcolo reward cooperativa (union-based)
7. _get_obs(): costruisce osservazione PyG per il prossimo step
```

### 5.3 Reward cooperativa (post-fix)

**Motivazione:** Con reward individuale, due robot nella stessa zona ricevevano entrambi reward per le stesse celle. Con **union-based reward**, solo le celle nuove rispetto all'unione di tutte le beliefs contribuiscono:

```python
union = OR(beliefs[a] == FREE  per ogni agente a)
team_reward = (|union_t| - |union_{t-1}|) / total_free_cells
rewards[a] = team_reward  per ogni a
```

**Effetto sul training:** incentiva la divergenza spaziale — un agente che segue l'altro non porta reward aggiuntiva.

### 5.4 Observation caching

`_graph_cache[agent]` memorizza `{nbr_coords, nbr_mask}` dall'ultima `_get_obs()`. Il `step()` usa questa cache per decodificare l'azione (indice → coordinate mondo del vicino). L'obs PyG stessa viene passata al modello.

---

## 6. Modello — `model/model.py`

### 6.1 GraphEncoder (GAT)

```
Input:  PyG Batch  (N_total nodi da B grafi; edge_index)
Output: curr_emb (B, H=128), nbr_embs (B, K=8, H), nbr_mask (B, K) bool
```

**Architettura:**

```
Linear(7 → 128)                         # input projection
  ↓
GATConv(128 → 128, heads=4) + residual + LayerNorm   # layer 1
  ↓
GATConv(128 → 128, heads=4) + residual + LayerNorm   # layer 2
  ↓
h  (N_total, 128)  — embedding di ogni nodo
  ↓  (estrazione vettorizzata, post-ottimizzazione)
curr_emb  = h[ptr[i] + curr_idx[i]]                  (B, 128)
nbr_embs  = h[ptr[i] + nbr_indices[i,k]]  + masking  (B, 8, 128)
```

**GATConv vs GraphTransformerLayer (vecchio):**

| | Vecchio | Nuovo |
|---|---|---|
| Tipo | Attenzione densa custom | Graph Attention Network (Veličković 2018) |
| Complessità | O(N²) per layer | O(E·H) = O(N·K·H) per layer |
| Padding fisso | Sì (360 nodi) | No (grafi variabili) |
| Dipendenza | Solo PyTorch | torch_geometric |

**Receptive field:** con 2 layer GAT, ogni nodo aggrega feature dai nodi a distanza ≤ 2 hop. Con K=8 vicini, questo copre una regione sostanziale del grafo locale.

**Estrazione curr/nbr vettorizzata (post-ottimizzazione):**
```python
curr_global = batch.ptr[:-1] + batch.curr_idx          # (B,) indici globali
curr_emb    = h[curr_global]                            # fancy indexing

nbr_global  = batch.ptr[:-1].unsqueeze(1) + nbr_local.clamp(min=0)  # (B, K)
nbr_embs    = h[nbr_global].masked_fill(nbr_mask.unsqueeze(-1), 0)
```

### 6.2 Actor (decentralizzato)

```
batch (PyG Batch, B grafi)  +  hidden (B, 128) | None
    ↓
GraphEncoder → curr_emb (B, 128)
    ↓
GRUCell(curr_emb, hidden) → new_hidden (B, 128)   ← integra storia episodio
    ↓
PointerHead(new_hidden, nbr_embs, nbr_mask) → logits (B, 8)
    ↓
Categorical(logits) → action (B,)
```

**GRU hidden state:** è responsabilità del caller mantenerlo tra i timestep. Viene azzerato a inizio episodio (`hidden=None` → GRU restituisce zero-initialized).

**In rollout collection:** `_actor_hiddens[a]` è un tensor `(N_envs, H)` che viene aggiornato ad ogni step. Quando un env termina, `_reset_env(n)` azzera la riga n.

### 6.3 PointerHead

```
query = GRUCell output  (B, H)
keys  = nbr_embs        (B, K, H)

q_proj(query).unsqueeze(1)  →  (B, 1, H)
k_proj(keys)                →  (B, K, H)
dot_product / sqrt(H)       →  (B, K)
masked_fill(mask, -inf)     →  logits (B, K)
```

Ispirato ai Pointer Networks (Vinyals 2015): il modello "punta" a uno dei K vicini invece di generare un'azione in uno spazio latente.

### 6.4 Critic (centralizzato CTDE)

```
batches = [Batch_agente_0, Batch_agente_1, ...]  (uno per agente, B grafi ciascuno)
    ↓
GraphEncoder (shared) su ogni batch → curr_emb_0 (B, H), curr_emb_1 (B, H)
    ↓
joint = concat([curr_emb_0, curr_emb_1], dim=-1)    (B, N_AGENTS·H = B, 256)
    ↓
GRUCell(joint, hidden_critic)                        (B, 128)
    ↓
Linear(128 → 64) → GELU → Linear(64 → 1)           (B, 1)   = V(s)
```

**CTDE (Centralized Training, Decentralized Execution):** il Critic vede le osservazioni di tutti gli agenti → stima V(s) globale. L'Actor vede solo la propria osservazione → politica decentralizzata.

Il **GraphEncoder è shared** tra Actor e Critic: i pesi della GATConv vengono addestrati sia dal segnale di policy che dal segnale di valore, il che può accelerare l'apprendimento delle rappresentazioni.

---

## 7. Buffer e GAE — `training/buffer.py`

### 7.1 Struttura

```
graph_data[a][t]  = lista di N Data PyG (un per env)   ← dimensione variabile
actions   (T, N, A)  long
log_probs (T, N, A)  float32
rewards   (T, N, A)  float32
dones     (T, N)     float32
values    (T, N)     float32   ← valori denormalizzati (scala reale)

actor_hiddens  list[A] di (N, H)   ← stato iniziale GRU per re-rolling
critic_hidden  (N, H)
```

### 7.2 GAE-lambda

```python
team_rewards = rewards.mean(dim=-1)   # (T, N) — media tra agenti

for t in reversed(range(T)):
    nonterminal = 1 - dones[t]
    next_val    = last_values  if t == T-1  else values[t+1]
    delta       = team_rewards[t] + γ·next_val·nonterminal - values[t]
    gae         = delta + γ·λ·nonterminal·gae
    advantages[t] = gae

returns = advantages + values
```

**Perché la media dei rewards?** Il Critic predice V(s) globale, non per-agente. La reward di training deve essere un segnale scalare per timestep.

### 7.3 Batching per PPO

`batches(n_minibatches)`:
- Permuta gli indici degli N env
- Divide in n_minibatches gruppi
- Per ogni gruppo: mantiene la dimensione temporale T intera (necessaria per BPTT)
- Normalizza i vantaggi: `(adv - mean) / (std + 1e-8)`

---

## 8. Value Normalizer — `training/value_normalizer.py`

**Algoritmo di Welford** (media e varianza online, O(1) per aggiornamento):

```python
total = count + batch_n
delta = batch_mean - mean
mean  = mean + delta * batch_n / total
var   = (var*count + batch_var*batch_n + delta²*count*batch_n/total) / total
count = total
```

**Uso nel training (MAPPO Recommendation #1):**

```
Critic predice: V_normalized(s)  ∈ ~N(0,1)
GAE usa:        denormalize(V_normalized) → V_real  (per delta e bootstrap)
Loss usa:       normalize(returns_real) → returns_normalized  (target per MSE)
```

Senza normalizzazione, i returns esplodono o implodono durante il training perché le reward esplorazione sono piccole frazioni (0.001-0.01) che si accumulano con γ=0.99.

---

## 9. Training Driver — `training/driver.py`

### 9.1 Configurazione (MAPPOConfig)

| Parametro | Default | Riferimento MAPPO |
|---|---|---|
| `n_envs` | 8 | Rec #5: batch grande |
| `rollout_len` | 128 | = MAX_EPISODE_STEP |
| `k_epochs` | 4 | Rec #3: ≤10 epochs |
| `n_minibatches` | 1 | Rec #3: no split |
| `clip_eps` | 0.2 | Rec #4: ≤0.2 |
| `tbptt_steps` | 16 | chunk per BPTT |
| `use_amp` | True (solo CUDA) | mixed precision |

### 9.2 Loop di raccolta rollout

```
per ogni step t in [0, rollout_len):
    per ogni agente a:
        batch = Batch.from_data_list([obs[n][a] for n in range(N)])
        logits, new_hidden = actor[a](batch, actor_hiddens[a])
        action = sample(Categorical(logits))
        actor_hiddens[a] = new_hidden

    critic_batches = [Batch per agente 0, Batch per agente 1]
    values_norm, critic_hidden = critic(critic_batches, critic_hidden)
    values = denormalize(values_norm)

    per ogni env n:
        obs, reward, done = env[n].step(actions[n])
        se done: reset env, azzera hidden states per env n

    buffer.add(...)
```

### 9.3 PPO Update con Truncated BPTT

**Perché TBPTT?** Il GRU ha stato ricorrente: la backprop completa attraverso T=128 step sarebbe O(T) in memoria (un computation graph da 128 livelli). TBPTT tronca a chunk di `tbptt_steps=16`, detachando il gradiente ai confini.

**Re-rolling del GRU:**
```
per ogni chunk [c_start, c_end) di 16 step:
    h = hidden_iniziale.detach()   ← nessun gradiente attraverso il confine
    per ogni t in [c_start, c_end):
        batch_t = Batch.from_data_list(graph_data[a][t])
        logits, h = actor(batch_t, h)
        chunk_lp[t] = log_prob(action[t])
    
    loss_chunk = PPO_clip(chunk_lp, lp_old, advantages[c_start:c_end])
    (loss_chunk * chunk_len / T).backward()   ← pesi proporzionali
```

**Nota:** actor e critic vengono aggiornati in due passi separati. Il `GradScaler` AMP gestisce la mixed precision.

### 9.4 Milestones e checkpointing

Il training salva automaticamente `ckpt_025.pt`, `ckpt_050.pt`, `ckpt_075.pt`, `ckpt_100.pt` ai traguardi del 25/50/75/100% degli step totali. `evaluate.py` usa questi checkpoint per confrontare il comportamento nei 4 stadi.

---

## 10. Utilities spaziali — `utils/utils.py` e `utils/quads.py`

### `utils/utils.py`

**`get_frontier_in_map(map_info)`** — cuore della frontier detection:
```
frontier = cella FREE con 2 ≤ vicini UNKNOWN ≤ 7
```
Il vincolo `> 1` esclude celle libere isolate (rumore). Il vincolo `< 8` esclude celle completamente circondate da unknown (irraggiungibili). Il downsampling a `FRONTIER_CELL_SIZE=0.8m` riduce la densità di frontiere adiacenti.

**`check_collision(start, end, map_info)`** — Bresenham line algorithm:
- Traccia il segmento da `start` a `end` nella mappa
- Restituisce `True` appena trova una cella non-FREE
- Usato per stabilire gli archi nel grafo (solo edge senza muri)

**`get_updating_node_coords(location, updating_map_info)`**:
- Genera griglia di punti su `NODE_RESOLUTION` nella finestra locale
- Filtra per celle libere e connesse (skimage `label()`)
- Connettività: solo nodi raggiungibili dal robot senza attraversare muri

### `utils/quads.py` — QuadTree

**Perché un QuadTree?** Il NodeManager ha bisogno di:
- `find((x, y))` → O(log N) invece di O(N) scan lineare
- `nearest_neighbors(point, k)` → O(log N + K) invece di O(N)

**Bug corretto (commit `0151877`):**
- `BoundingBox.center` era relativo invece che assoluto → nearest_neighbors restituiva risultati sbagliati
- `nearest_neighbors()` nel caso limite non riordinava per distanza

---

## 11. Evaluation — `scripts/evaluate.py`

Due modalità:

**Run mode** (default): carica i 4 milestone checkpoint, esegue un episodio su **la stessa mappa** con **lo stesso seed** per confronto diretto. Salva GIF in `docs/`.

**Single-checkpoint mode** (`--checkpoint PATH`): valuta N episodi, aggrega statistiche (mean/std di explored rate e return).

**Rendering:** per ogni agente, `_render_frame()` disegna:
- Belief map (sfondo)
- Grafo di esplorazione (bordi grigi, nodi verdi=attivi, grigi=inattivi)
- Posizioni robot (cerchio = owner, X = altri)

---

## 12. Fix e ottimizzazioni applicate

### 12.1 Bug critici corretti

| Problema | File | Riga | Correzione |
|---|---|---|---|
| `get_local_obs._feat()` restituiva 6 feature su NODE_INPUT_DIM=7 | `node_manager.py` | 149 | Aggiunto `guidepost=0.0` come 7° elemento |
| `path_set` usava `np.float64` come chiave vs `float` nel set | `node_manager.py` | 262 | `float(entry.data.coords[...])` esplicito |
| `nbr.tolist()` restituiva lista invece di tupla | `node_manager.py` | (a_star) | `(float(nbr[0]), float(nbr[1]))` |
| A\* iterava su `neighbor_list[0]` (self-reference) | `node_manager.py` | (a_star) | `neighbor_list[1:]` |
| `dijkstra_path` non gestiva il nuovo formato `prev` | `node_manager.py` | 409 | `prev.get(node)` invece di `prev[node]` |

### 12.2 Ottimizzazioni di performance

| Cosa | Prima | Dopo | Impatto |
|---|---|---|---|
| `dijkstra()` | `min()` su `set` Python → O(N²) | Lazy heapq → O(E log V) | ~5-10× su 360 nodi |
| `a_star()` | `min()` su `set` Python → O(N²) | Heapq A\* → O(E log V) | ~5-10× su 360 nodi |
| `GraphEncoder.forward()` | Loop Python `for i in range(B)` | Tensor fancy indexing | Elimina O(B) Python overhead |

### 12.3 Reward cooperativa

| Aspetto | Prima | Dopo |
|---|---|---|
| Reward agent | Δ celle propria belief | Δ unione di tutte le beliefs |
| Double-counting | Sì (due agenti stessa zona = 2× reward) | No (unione conta ogni cella una volta) |
| Incentivo divergenza | Assente | Esplicito |

---

## 13. Cosa manca — Direzioni future (Theory of Mind)

Il README riporta: *"Theory of Mind module (belief sharing at rendezvous) — in progress"*

### 13.1 Rendezvous detection

Logica da aggiungere in `env.step()`: quando due robot sono nel raggio di comunicazione (`‖pos_i - pos_j‖ < communication_range`), scatta un evento di rendezvous.

### 13.2 Belief merging

Al rendezvous, ogni robot riceve la belief map dell'altro (o la loro unione). Questo richiederebbe:
- `beliefs[a]` aggiornato con le celle rivelate da `b`
- `node_managers[a]` aggiornato con i nodi del grafo di `b`

### 13.3 Theory of Mind encoding nel modello

Il commento in `model.py` segnala:
> "In Theory of Mind mode it will encode the estimated state of teammates between rendezvous events"

Questo implica un modulo aggiuntivo che, partendo dall'ultimo stato noto del compagno (al rendezvous), stima dove potrebbe trovarsi ora e cosa potrebbe aver esplorato. Questo richiederebbe probabilmente:
- Un secondo GRU "ToM" che predice lo stato del compagno
- Input al `GraphEncoder` arricchito con le stime ToM

### 13.4 `prob_occupied` aggiornato dinamicamente

`feature[5]` è ora aggiornato solo quando il robot può vedere esattamente dove si trova il compagno (stessa posizione nel QuadTree). Con il modulo ToM, verrebbe aggiornato con le stime probabilistiche tra rendezvous.

---

## 14. Flusso completo — dalla mappa alla gradient update

```
PNG mappa
  ↓ _load_map()
  binary grid (H, W)
  ↓ env.reset()
  beliefs iniziali + grafo iniziale
  ↓ _get_obs() → get_graph_obs_pyg()
  PyG Data (N nodi, E archi, feature 7D)
  ↓ Batch.from_data_list([Data × N_envs])
  PyG Batch (N_total nodi, archi accumulati)
  ↓ GraphEncoder (GATConv × 2)
  h: (N_total, 128) — embedding di ogni nodo
  ↓ estrazione vettorizzata
  curr_emb: (B, 128), nbr_embs: (B, 8, 128)
  ↓ GRUCell
  hidden: (B, 128) — contesto temporale
  ↓ PointerHead
  logits: (B, 8)
  ↓ Categorical.sample()
  action: (B,) — indice 0-7
  ↓ env.step()  [decoding: action → world coords del vicino]
  obs_new, reward, done
  ↓ buffer.add()
  [dopo T=128 step]
  ↓ bootstrap value + compute_gae()
  advantages: (T, N), returns: (T, N)
  ↓ K_EPOCHS=4 PPO updates con TBPTT
  ↓ Adam.step() su actor_params e critic_params
  [ripete da rollout collection]
```

---

*Documento generato: 2026-05-04*
