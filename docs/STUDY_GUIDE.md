# Scaletta di studio — TOM Project

Questa guida è pensata per studiare il codice in ordine logico di dipendenza,
partendo dai concetti più semplici e costruendo gradualmente la comprensione
dell'intero sistema.

---

## Prerequisiti teorici

Prima di leggere il codice è utile avere chiari questi concetti:

| Concetto | Perché serve | Riferimento |
|---|---|---|
| Reinforcement Learning (policy gradient) | Base di MAPPO | Sutton & Barto cap. 13 |
| PPO (Proximal Policy Optimization) | L'algoritmo di training | Schulman 2017 |
| MAPPO | Estensione multi-agente di PPO | Yu et al. 2022 |
| Graph Neural Networks | L'encoder spaziale usa GAT | Veličković 2018 |
| GRU (Gated Recurrent Unit) | Memoria temporale della policy | Cho et al. 2014 |
| CTDE (Centralised Training, Decentralised Execution) | Paradigma multi-agente | MADDPG, MAPPO |
| Frontier-based exploration | Come il robot decide dove andare | Yamauchi 1997 |
| Pointer Networks | La testa di azione del modello | Vinyals 2015 |

---

## Fase 1 — Fondamenta (½ giornata)

### Step 1.1 — Costanti globali

**File:** [`parameter.py`](../parameter.py)

Leggi e memorizza ogni costante. Capire queste è capire il sistema:
- Che valore ha ogni cella della mappa? (`FREE=255`, `OCCUPIED=1`, `UNKNOWN=127`)
- Quanti robot ci sono? Quanto grande è il sensore?
- Cosa sono `NODE_RESOLUTION`, `K_SIZE`, `NODE_INPUT_DIM`?
- Perché `NODE_INPUT_DIM = 7`? (guarda il commento sul feature vector)

**Domanda di verifica:** A quanto corrisponde `SENSOR_RANGE = 10` in celle? (risposta: 25 celle, perché `10/0.4 = 25`)

### Step 1.2 — Struttura delle mappe

**File:** [`utils/env.py`](../utils/env.py) → metodo `_load_map()`

- Come viene caricata e binarizzata una PNG?
- Cosa fa `block_reduce(raw, 2, np.min)`? (dimezza la risoluzione prendendo il minimo in finestre 2×2 — garantisce che un muro sottile 1px non sparisca)
- Perché la soglia è `> 150 OR (50 ≤ raw ≤ 80)`?

---

## Fase 2 — Simulazione dell'ambiente (½ giornata)

### Step 2.1 — Sensore LiDAR

**File:** [`utils/sensor.py`](../utils/sensor.py)

- Leggi `sensor_work()` riga per riga
- Capire la vectorizzazione: `xs = x0 + cos(angles) × t` genera tutti i (720, 25) punti contemporaneamente
- Come viene trovato il "primo muro" per ogni raggio? (`wall_hit.argmax(axis=1)`)
- Perché 720 raggi invece di 360? (gap artefact a distanze maggiori)
- Cosa aggiorna `robot_belief`? (solo le celle visibili diventano FREE o OCCUPIED)

**Esercizio:** disegna su carta un robot al centro e 3 raggi. Descrivi cosa succede quando un raggio colpisce un muro.

### Step 2.2 — Utilities di mappa

**File:** [`utils/utils.py`](../utils/utils.py)

- `MapInfo`: cos'è e perché esiste (window locale vs mappa globale)
- `get_frontier_in_map()`: **leggi attentamente** — è il cuore dell'esplorazione
  - Cos'è una frontier? (cella FREE con 2-7 vicini UNKNOWN)
  - Perché il limite inferiore è 2 (non 1)?
  - Cosa fa `_frontier_downsample()`?
- `check_collision()`: Bresenham line — traccia un segmento e controlla i muri
- `get_updating_node_coords()`: griglia di nodi candidati + filtro connettività

### Step 2.3 — QuadTree

**File:** [`utils/quads.py`](../utils/quads.py)

Non è necessario capire ogni riga di implementazione. Capire:
- Cos'è un QuadTree e perché è O(log N) per le query
- Quali metodi usa NodeManager: `insert`, `find`, `nearest_neighbors`
- Perché si usa un QuadTree invece di un dizionario Python? (nearest_neighbor)

**Lettura selettiva:** classi `Point`, `BoundingBox`, e l'interfaccia `QuadTree` (metodi pubblici). L'implementazione interna di `QuadNode` può essere skippata.

---

## Fase 3 — Grafo di esplorazione (1 giornata) ← Il modulo più complesso

### Step 3.1 — La classe `Node`

**File:** [`utils/node_manager.py`](../utils/node_manager.py) → classe `Node` (in fondo al file)

- Leggi tutti gli attributi e il loro significato
- `_init_frontiers()`: come vengono filtrate le frontiere alla creazione del nodo?
  - Filtro 1: distanza < `utility_range`
  - Filtro 2: nessuna collisione sulla linea nodo-frontiera
- `update_observable_frontiers()`: remove stale frontiers + add new ones
- `update_neighbor_nodes()`: il ciclo 3×3 che stabilisce gli archi
  - Perché `neighbor_list[0] = self.coords`? (convenzione: indice 0 = self)
  - Quando `need_update_neighbor` diventa False?
- `set_visited()`: perché imposta `need_update_neighbor = False`?

### Step 3.2 — `NodeManager.update_graph()`

**File:** [`utils/node_manager.py`](../utils/node_manager.py) → `update_graph()`

- Segui il flusso step-by-step
- Perché `far = np.linalg.norm(...) > 2 * sensor_range` impedisce l'update?
- Cos'è `updating_map_info`? (finestra locale centrata sul robot, non la mappa intera)

### Step 3.3 — `get_graph_obs_pyg()` ← Lettura fondamentale

**File:** [`utils/node_manager.py`](../utils/node_manager.py) → `get_graph_obs_pyg()`

Questa funzione è il punto di contatto tra l'ambiente e il modello. Leggila **3 volte**.

Prima lettura: struttura generale (cosa entra, cosa esce)  
Seconda lettura: feature vector riga per riga (come vengono calcolate le 7 feature)  
Terza lettura: il calcolo del **guidepost** (Dijkstra + A\* + path_set)

Domande:
- Cosa sono `curr_nbr_indices` e `curr_nbr_mask`? Perché -1 indica padding?
- Perché le coordinate sono relative al nodo corrente?
- Perché il guidepost è utile quando tutti i vicini hanno `utility = 0`?

### Step 3.4 — Pathfinding: Dijkstra e A\*

**File:** [`utils/node_manager.py`](../utils/node_manager.py) → `dijkstra()` e `a_star()`

- Dijkstra lazy con heapq: come funziona l'entry "stale" (`if d > dist.get(u)`)
- A\* con euristica euclidea: perché è più efficiente di Dijkstra per destinazione nota
- Come vengono usati i risultati in `get_graph_obs_pyg()`?

---

## Fase 4 — Ambiente completo (½ giornata)

### Step 4.1 — `TOMEnv`

**File:** [`utils/env.py`](../utils/env.py)

Leggi nell'ordine:
1. `__init__()` — capire i parametri configurabili
2. `reset()` — traccia la sequenza completa di inizializzazione
3. `step()` — **il cuore del ciclo simulazione**:
   - Come viene decodificata l'azione (indice → coordinate mondo)?
   - Perché si usa `_graph_cache`?
   - Sequenza: move → scan → update_graph → compute_reward → build_obs
4. `_follow_path()` — interpolazione e sub-step
5. Reward cooperativa: `union |= (beliefs[a] == FREE)`

**Domanda critica:** Perché la reward usa l'unione delle beliefs invece della belief individuale?

---

## Fase 5 — Il modello (½ giornata)

### Step 5.1 — GraphEncoder

**File:** [`model/model.py`](../model/model.py) → `GraphEncoder`

- `_encode()`: cosa fa GATConv? Confrontalo mentalmente con l'attenzione densa
- `forward()`: **leggi la versione vettorizzata** — capisci perché `ptr[:-1]`
  - `batch.ptr` = `[0, n0, n0+n1, ...]` — start index di ogni grafo nel batch
  - `batch.ptr[:-1] + batch.curr_idx` = indice globale del nodo corrente

### Step 5.2 — PointerHead

**File:** [`model/model.py`](../model/model.py) → `PointerHead`

- query = hidden GRU, keys = K embeddings vicini
- `q_proj(query).unsqueeze(1) * k_proj(keys)` → dot product scalato
- `masked_fill(mask, -inf)` → i slot invalidi non vengono mai selezionati
- Perché è meglio di un MLP classico per questo compito?

### Step 5.3 — Actor e Critic

**File:** [`model/model.py`](../model/model.py)

- Actor: segui il forward pass con le shape esplicite a ogni step
- Critic: perché concatena gli embedding di tutti gli agenti? (CTDE)
- Perché `GraphEncoder` è condiviso? (pesi addestrati da entrambi i segnali)
- `obs_to_pyg_batch()`: come un singolo Data diventa un Batch di dimensione 1?

---

## Fase 6 — Training MAPPO (1 giornata)

### Step 6.1 — RolloutBuffer

**File:** [`training/buffer.py`](../training/buffer.py)

- Struttura ibrida: lista PyG Data + tensori pre-allocati (perché due strategie?)
- `add()`: cosa viene memorizzato ad ogni timestep
- `compute_gae()`: implementa la formula a mente, poi leggi il codice
  - Perché il loop va all'indietro (reversed)?
  - Cosa è `nonterminal`? Perché moltiplicarlo per il valore futuro?
- `batches()`: perché si mantiene la dimensione T intera? (TBPTT)

### Step 6.2 — ValueNormalizer

**File:** [`training/value_normalizer.py`](../training/value_normalizer.py)

- Algoritmo di Welford: update incrementale di media e varianza
- Perché servono `normalize()` e `denormalize()`? (Critic predice normalizzato, GAE lavora in scala reale)

### Step 6.3 — MAPPODriver — raccolta rollout

**File:** [`training/driver.py`](../training/driver.py) → `_collect_rollout()`

Segui il codice step-by-step per **un singolo timestep**:
1. `_make_pyg_batch([obs[n][0] for n in range(N)])` — batch degli N env per agente 0
2. `actor(batch, hidden)` → logits, new_hidden
3. `Categorical(logits).sample()` → azioni
4. `critic(critic_batches, critic_hidden)` → V(s) normalizzato
5. `denormalize()` → V(s) reale per GAE
6. `env[n].step(actions[n])` → obs, reward, done
7. `_reset_env(n)` se done — perché azzera solo `hidden[env_idx]` e non tutto?

### Step 6.4 — MAPPODriver — PPO update con TBPTT

**File:** [`training/driver.py`](../training/driver.py) → `_ppo_update()`

Questa è la parte più complessa. Studia in tre passate:

**Passata 1:** struttura generale
- Bootstrap → GAE → K_EPOCHS × (actor update, critic update)

**Passata 2:** Actor update con TBPTT
- Perché `h = h_chunk[a].detach()`? (blocca il gradiente al confine del chunk)
- `chunk_actor_loss * (c_end - c_start) / T_b`: perché questo peso? (somma ponderata dei chunk ≡ loss sull'intera sequenza)
- Cosa fa `ratio = exp(log_prob_new - log_prob_old)` in PPO? (importance sampling)
- Cosa fa `clamp(1-ε, 1+ε)`? (vincolo PPO)

**Passata 3:** AMP (mixed precision)
- `GradScaler.scale(loss).backward()` → gradient in float16
- `scaler.unscale_()` prima del gradient clipping → back in float32
- `scaler.step(optimizer)` → aggiornamento pesi

---

## Fase 7 — Evaluation e testing (½ giornata)

### Step 7.1 — Agent wrapper

**File:** [`training/agent.py`](../training/agent.py)

- Perché esiste questo wrapper? (nasconde la gestione dello stato GRU per eval)
- Come differisce da come il driver gestisce gli hidden states?

### Step 7.2 — Evaluate

**File:** [`scripts/evaluate.py`](../scripts/evaluate.py)

- `load_actors()`: come viene ricostruita la rete dal checkpoint?
- `run_episode()`: confronta con `_collect_rollout()` nel driver — differenze?
- `_render_frame()`: come viene costruita la visualizzazione?

### Step 7.3 — Test environment

**File:** [`scripts/test_env.py`](../scripts/test_env.py)

Esegui questo script con azioni casuali:
```bash
python scripts/test_env.py
```
Guarda la GIF risultante. Riesci a vedere il LiDAR che illumina le celle? I nodi del grafo che si formano?

---

## Fase 8 — Il progetto di tesi (Theory of Mind)

Dopo aver capito il baseline, studia cosa manca.

### Cosa implementare (per ordine di difficoltà)

**Livello 1 — Semplice (warm-up):**
- Aggiungere metriche di evaluation strutturate (CSV/JSON) in `evaluate.py`
- Aggiungere collision detection tra agenti in `env.py`

**Livello 2 — Medio (ToM foundation):**
- Rendezvous detection in `env.step()`: `‖pos_i - pos_j‖ < threshold`
- Belief merging al rendezvous: OR delle due belief maps
- Aggiornamento del grafo con i nodi del compagno

**Livello 3 — Avanzato (ToM encoding):**
- Modulo predittivo per lo stato del compagno tra rendezvous
  - Input: posizione/grafo al rendezvous + step trascorsi
  - Output: stima della posizione attuale e delle zone esplorate
- Integrazione della stima ToM nelle feature dei nodi (`prob_occupied` dinamico)
- Modifica di `GraphEncoder` per codificare la stima ToM

### Domande aperte per la tesi

1. La reward union-based incentiva abbastanza la divergenza? Serve un termine di bonus esplicito per distanza tra agenti?
2. I grafi dei due agenti convergono verso la stessa struttura — conviene mergiare i grafi al rendezvous invece di solo le belief maps?
3. Il guidepost feature aiuta nel caso di mappe con corridoi lunghi? Come misurarlo?
4. Shared weights vs separate weights: quando conviene avere pesi separati?
5. N_AGENTS > 2: la dimensione del joint embedding del Critic scala linearmente. Fino a quanti agenti è pratico?

---

## Mappa delle dipendenze tra file

```
parameter.py                        ← nessuna dipendenza interna
    ↑ (importato da tutto)
utils/quads.py                      ← solo math
utils/sensor.py                     ← numpy, parameter
utils/utils.py                      ← numpy, skimage, parameter
utils/node_manager.py               ← heapq, math, numpy, torch, quads, utils, parameter
utils/env.py                        ← numpy, pettingzoo, sensor, node_manager, utils, parameter
model/model.py                      ← torch, torch_geometric, parameter
training/value_normalizer.py        ← numpy, torch
training/buffer.py                  ← torch, parameter, model
training/agent.py                   ← torch, model
training/driver.py                  ← torch, numpy, parameter, model, buffer, value_normalizer, env
train.py                            ← torch, training/driver
scripts/evaluate.py                 ← torch, utils/env, model, parameter
scripts/test_env.py                 ← numpy, utils/env, parameter
```

**Ordine di studio consigliato** (topological sort delle dipendenze):
```
parameter → sensor → utils → quads → node_manager → env
                                                      ↓
model (GraphEncoder → PointerHead → Actor → Critic)  ↓
      ↓                                              ↓
value_normalizer → buffer → driver ←────────────────┘
                     ↓
                  agent → evaluate
```

---

## Checklist di comprensione

Dopo lo studio, dovresti essere in grado di rispondere a queste domande senza guardare il codice:

### Ambiente
- [ ] Come viene rappresentata una mappa in memoria? (numpy int32, FREE=255, OCC=1, UNK=127)
- [ ] Quanti raggi LiDAR? A quale risoluzione angolare?
- [ ] Cos'è una frontier? Come viene rilevata?
- [ ] Cosa fa `update_graph()` ad ogni step?
- [ ] Perché la reward è union-based? Qual era il problema della reward individuale?

### Grafo
- [ ] Dove sono posizionati i nodi? (griglia globale a NODE_RESOLUTION=4m)
- [ ] Quante feature ha ogni nodo? Cosa rappresenta la feature 6 (guidepost)?
- [ ] Come vengono stabiliti gli archi? (check_collision + 3×3 grid)
- [ ] Come funziona il QuadTree? Quando viene usato `nearest_neighbors`?
- [ ] Perché `neighbor_list[0] = self.coords`?

### Modello
- [ ] Cosa sono `curr_emb` e `nbr_embs`? Come vengono estratti dal batch PyG?
- [ ] Perché il GRU porta contesto temporale? Cosa succederebbe senza?
- [ ] Come funziona il PointerHead? Perché non un MLP classico?
- [ ] Cos'è CTDE? Come lo implementa il Critic?
- [ ] I pesi del GraphEncoder sono condivisi tra Actor e Critic? Perché?

### Training
- [ ] Cos'è GAE-λ? Perché si calcola all'indietro?
- [ ] Cos'è il Truncated BPTT? Perché `detach()` ai confini del chunk?
- [ ] Perché il ValueNormalizer? Cosa succederebbe senza?
- [ ] Cosa succede quando un env termina prima della fine del rollout?
- [ ] Cosa fa `clip_eps`? Quale problema risolve in PPO?

---

*Documento generato: 2026-05-04*
