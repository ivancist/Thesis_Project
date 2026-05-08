import os
import numpy as np
import gymnasium
from pettingzoo import ParallelEnv
from skimage import io
from skimage.measure import block_reduce

from parameter import *
from utils.sensor import sensor_work
from utils.node_manager import NodeManager, Node
from utils.utils import MapInfo, get_frontier_in_map, check_collision

_SENSOR_CELLS = round(SENSOR_RANGE / CELL_SIZE)

# Approximate observation space shape (actual obs are PyG Data objects)
_OBS_SPACE_PLACEHOLDER = gymnasium.spaces.Dict({
    "node_feats":       gymnasium.spaces.Box(-np.inf, np.inf, (1, NODE_INPUT_DIM), np.float32),
    "curr_idx":         gymnasium.spaces.Discrete(10000),
    "curr_nbr_indices": gymnasium.spaces.Box(-1, 10000, (K_SIZE,), np.int64),
    "curr_nbr_mask":    gymnasium.spaces.MultiBinary(K_SIZE),
})


class TOMEnv(ParallelEnv):
    """
    2D multi-robot exploration environment (PettingZoo ParallelEnv).

    Maps
    ----
    4000 PNG files in the ``maps/`` directory.  Each reset picks one by
    episode_index (mod len), binarises it to FREE/OCCUPIED, and halves the
    resolution via block_reduce (2×2 min-pool).

    Observations
    ------------
    Each agent receives a ``torch_geometric.data.Data`` object from
    ``NodeManager.get_graph_obs_pyg``.  The actual obs space registered with
    PettingZoo is a placeholder Dict — PettingZoo only needs the space object
    for type checking, not the exact shape (graphs are variable-size).

    Actions
    -------
    Discrete(K_SIZE=8) — selects one of up to 8 neighbouring graph nodes.
    Invalid indices (padding slots) → agent stays in its current position.

    Reward (cooperative, team)
    --------------------------
    All agents receive the SAME scalar reward each step:
        team_reward = (|union_beliefs_t| − |union_beliefs_{t−1}|) / total_free
    This prevents double-counting (two robots in the same area ≠ double reward)
    and incentivises spatial divergence.

    Episode termination
    -------------------
    Only truncation (step_count ≥ max_episode_step=128).  No natural terminal
    state: robots always keep moving regardless of how much is explored.

    Internal state (reset each episode)
    ------------------------------------
    ground_truth  : (H, W) int32 — binary map, never changes during episode
    beliefs       : dict[agent → (H, W) int32] — per-agent belief map
    positions     : dict[agent → (2,) int32]   — cell coordinates
    node_managers : dict[agent → NodeManager]
    _graph_cache  : dict[agent → {nbr_coords, nbr_mask}] — decoded from last obs
    _sim_paths    : dict[agent → list[(cx,cy)]] — sub-step positions for renderer
    """

    metadata = {"render_modes": ["human"], "name": "tom_v0"}

    def __init__(self, map_dir="maps", render_mode=None, max_episode_step=None,
                 use_communication=True):
        self.map_dir             = map_dir
        self.render_mode         = render_mode
        self.possible_agents     = [f"robot_{i}" for i in range(N_AGENTS)]
        self.max_episode_step    = max_episode_step if max_episode_step is not None else MAX_EPISODE_STEP
        self.use_communication   = use_communication and (COMM_RANGE > 0)
        self._comm_range_cells   = COMM_RANGE / CELL_SIZE
        self._graph_cache        = {}   # keyed by agent; populated in _get_obs
        self._sim_paths          = {}   # keyed by agent; list of (cx,cy) sub-steps

    # ------------------------------------------------------------------
    # Spaces
    # ------------------------------------------------------------------
    def observation_space(self, agent):
        # Actual observations are PyG Data objects (variable-size graphs).
        # This placeholder satisfies PettingZoo's type contract.
        return _OBS_SPACE_PLACEHOLDER

    def action_space(self, agent):
        return gymnasium.spaces.Discrete(K_SIZE)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None, episode_index=0):
        if seed is not None:
            np.random.seed(seed)

        self.agents       = self.possible_agents[:]
        self.step_count   = 0
        self._graph_cache = {}
        self._sim_paths   = {}

        self.ground_truth, self._spawn_mask = self._load_map(episode_index)
        self._total_free  = max(int(np.sum(self.ground_truth == FREE)), 1)
        H, W = self.ground_truth.shape

        self.map_origin_x = 0.0
        self.map_origin_y = 0.0

        self.beliefs = {
            a: np.full((H, W), UNKNOWN, dtype=np.int32)
            for a in self.agents
        }

        self.positions = self._sample_cluster_spawn()

        self.node_managers = {
            a: NodeManager(sensor_range=SENSOR_RANGE, agent_id=i)
            for i, a in enumerate(self.agents)
        }

        for a in self.agents:
            self.beliefs[a] = sensor_work(
                self.positions[a], _SENSOR_CELLS,
                self.beliefs[a], self.ground_truth,
            )
            self._update_agent_graph(a, current_time=0)

        self._prev_explored = {
            a: int(np.sum(self.beliefs[a] == FREE))
            for a in self.agents
        }
        # Union of all agents' beliefs — used for cooperative team reward
        union = np.zeros(self.ground_truth.shape, dtype=bool)
        for a in self.agents:
            union |= (self.beliefs[a] == FREE)
        self._prev_union_explored = int(np.sum(union))

        observations = {a: self._get_obs(a) for a in self.agents}
        infos        = {a: {} for a in self.agents}
        return observations, infos

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(self, actions):
        H, W = self.ground_truth.shape

        # Check revisit BEFORE moving: if the target node is already visited
        # (by this agent or by the teammate via graph merge), flag the penalty.
        revisit_penalty = {}
        for a, act in actions.items():
            cache = self._graph_cache.get(a)
            if cache is None:
                continue
            act_i = int(act)
            if act_i < K_SIZE and not cache["nbr_mask"][act_i]:
                target_world = cache["nbr_coords"][act_i]
                entry = self.node_managers[a].nodes_dict.find(
                    (float(target_world[0]), float(target_world[1]))
                )
                if entry is not None and entry.data.visited:
                    revisit_penalty[a] = -REVISIT_PENALTY

        self._sim_paths = {}
        for a, act in actions.items():
            cache = self._graph_cache.get(a)
            if cache is None:
                self._sim_paths[a] = []
                continue
            act_i = int(act)
            if act_i < K_SIZE and not cache["nbr_mask"][act_i]:
                target_world = cache["nbr_coords"][act_i]
                target_cell  = self._world_to_cell(target_world)
                self._follow_path(a, target_cell, H, W)
            else:
                cx, cy = int(self.positions[a][0]), int(self.positions[a][1])
                self._sim_paths[a] = [(cx, cy)]

        for a in self.agents:
            self.beliefs[a] = sensor_work(
                self.positions[a], _SENSOR_CELLS,
                self.beliefs[a], self.ground_truth,
            )
            self._update_agent_graph(a, current_time=self.step_count)

        # ── Belief sharing via communication ──────────────────────────────
        # After each agent has scanned its surroundings, check all pairs.
        # If two agents are within COMM_RANGE and have line-of-sight (direct
        # or around a corner), they merge their belief maps (each gets the
        # union: FREE beats UNKNOWN beats OCCUPIED).  The graph is then
        # re-updated with the expanded knowledge.
        if self.use_communication and len(self.agents) > 1:
            for i, a in enumerate(self.agents):
                for b in self.agents[i + 1:]:
                    if self._can_communicate(a, b):
                        merged = np.maximum(self.beliefs[a], self.beliefs[b])
                        # np.maximum picks FREE(255) over OCCUPIED(1), erasing walls.
                        # Force OCCUPIED back wherever either agent observed a wall.
                        occupied_mask = (
                            (self.beliefs[a] == OCCUPIED) | (self.beliefs[b] == OCCUPIED)
                        )
                        merged[occupied_mask] = OCCUPIED
                        self.beliefs[a] = merged
                        self.beliefs[b] = merged.copy()
                        self._merge_graphs(a, b)
                        self._update_agent_graph(a, current_time=self.step_count)
                        self._update_agent_graph(b, current_time=self.step_count)

        self.step_count += 1

        # Team reward: fraction of new cells revealed by *any* agent this step.
        # Using the union of all beliefs prevents double-counting cells explored
        # by multiple agents and encourages spatial divergence.
        union = np.zeros(self.ground_truth.shape, dtype=bool)
        for a in self.agents:
            union |= (self.beliefs[a] == FREE)
        union_explored = int(np.sum(union))
        team_reward    = (union_explored - self._prev_union_explored) / self._total_free
        # Negative per-step baseline (MARVEL-style): stronger pressure to explore quickly
        # rather than dawdle. Without this, "do nothing" yields reward 0 = neutral.
        team_reward   -= 0.01
        self._prev_union_explored = union_explored

        rewards = {}
        for a in self.agents:
            explored               = int(np.sum(self.beliefs[a] == FREE))
            rewards[a]             = team_reward + revisit_penalty.get(a, 0.0)
            self._prev_explored[a] = explored

        observations = {a: self._get_obs(a) for a in self.agents}
        infos        = {a: {"explored_rate": self._prev_explored[a] / self._total_free}
                        for a in self.agents}

        # Natural termination: all frontier nodes exhausted across all agents.
        # Mirrors MARVEL's done condition (utility.sum() == 0).
        # Awards a terminal bonus to incentivise completing the map.
        natural_done = all(
            not any(e.data.utility > 0 for e in nm.nodes_dict)
            for nm in self.node_managers.values()
        )
        if natural_done:
            for a in self.agents:
                rewards[a] += TERMINAL_BONUS
            terminations = {a: True  for a in self.agents}
            truncations  = {a: False for a in self.agents}
            self.agents  = []
        else:
            terminations = {a: False for a in self.agents}
            truncations  = {a: self.step_count >= self.max_episode_step
                            for a in self.agents}
            if all(truncations.values()):
                self.agents = []

        return observations, rewards, terminations, truncations, infos

    # ------------------------------------------------------------------
    # Graph update helper
    # ------------------------------------------------------------------
    def _update_agent_graph(self, agent, current_time=0):
        """Recompute frontiers in the local window and update the exploration graph."""
        belief    = self.beliefs[agent]
        map_info  = MapInfo(belief, self.map_origin_x, self.map_origin_y, CELL_SIZE)
        upd_info  = self._get_updating_map_info(agent, belief)
        world_pos = self._cell_to_world(self.positions[agent])
        frontiers = get_frontier_in_map(upd_info)

        self.node_managers[agent].update_graph(
            world_pos, frontiers, upd_info, map_info, current_time
        )

        nm   = self.node_managers[agent]
        node = nm.nodes_dict.find((world_pos[0], world_pos[1]))
        if node is not None:
            node.data.set_visited(current_time)

    def _get_updating_map_info(self, agent, belief):
        H, W   = belief.shape
        wx, wy = self._cell_to_world(self.positions[agent])
        half   = UPDATING_MAP_SIZE / 2

        x0w = max(wx - half, self.map_origin_x)
        y0w = max(wy - half, self.map_origin_y)
        x1w = min(wx + half, self.map_origin_x + (W - 1) * CELL_SIZE)
        y1w = min(wy + half, self.map_origin_y + (H - 1) * CELL_SIZE)

        x0w = round((x0w // CELL_SIZE + 1) * CELL_SIZE, 1)
        y0w = round((y0w // CELL_SIZE + 1) * CELL_SIZE, 1)
        x1w = round((x1w // CELL_SIZE)     * CELL_SIZE, 1)
        y1w = round((y1w // CELL_SIZE)     * CELL_SIZE, 1)

        x0c = round((x0w - self.map_origin_x) / CELL_SIZE)
        y0c = round((y0w - self.map_origin_y) / CELL_SIZE)
        x1c = round((x1w - self.map_origin_x) / CELL_SIZE)
        y1c = round((y1w - self.map_origin_y) / CELL_SIZE)

        updating_map = belief[y0c:y1c + 1, x0c:x1c + 1]
        return MapInfo(updating_map, x0w, y0w, CELL_SIZE)

    # ------------------------------------------------------------------
    # Observation builder
    # ------------------------------------------------------------------
    def _get_obs(self, agent):
        """
        Build the PyG observation and populate _graph_cache for step().

        _graph_cache[agent] stores world coords of the K neighbours so that
        step() can convert action index → movement target without re-running
        the graph query.
        """
        nm        = self.node_managers[agent]
        world_pos = self._cell_to_world(self.positions[agent])

        other_positions = [
            self._cell_to_world(self.positions[a])
            for a in self.agents if a != agent
        ]

        pyg_data, nbr_coords, nbr_mask = nm.get_graph_obs_pyg(
            world_pos, other_positions, self.step_count
        )

        # Cache: action i → world coords of the i-th neighbour (for step())
        self._graph_cache[agent] = {
            "nbr_coords": nbr_coords,  # (K_SIZE, 2) world coords, zeros for padding
            "nbr_mask":   nbr_mask,    # (K_SIZE,) bool
        }

        return pyg_data

    # ------------------------------------------------------------------
    # Path follower (MARVEL-style np.linspace interpolation)
    # ------------------------------------------------------------------
    def _follow_path(self, agent, target_cell, H, W):
        """
        Move the agent from its current cell toward target_cell in NUM_SIM_STEPS
        sub-steps (linear interpolation), scanning with LiDAR at each sub-step.

        Sub-steps serve two purposes:
        1. Smooth GIF rendering (robot visibly moves along the edge).
        2. Intermediate LiDAR scans reveal cells along the path, not just
           at the destination.

        Movement stops early if the next sub-step cell is out-of-bounds or
        occupied (wall).  The graph is NOT updated here — caller does it once
        after all agents have moved, using the final position.

        Populates self._sim_paths[agent] with the visited (cx, cy) cells
        for the renderer.
        """
        start  = self.positions[agent].copy()
        interp = np.linspace(start, target_cell, NUM_SIM_STEPS + 1)[1:]
        interp = np.round(interp).astype(int)

        path = []
        for cx, cy in interp:
            if 0 <= cx < W and 0 <= cy < H and self.ground_truth[cy, cx] == FREE:
                self.positions[agent] = np.array([cx, cy])
                self.beliefs[agent]   = sensor_work(
                    self.positions[agent], _SENSOR_CELLS,
                    self.beliefs[agent], self.ground_truth,
                )
                path.append((int(cx), int(cy)))
            else:
                break

        self._sim_paths[agent] = path

    # ------------------------------------------------------------------
    # Communication helpers
    # ------------------------------------------------------------------
    def _can_communicate(self, agent_a, agent_b) -> bool:
        """
        True if agent_a and agent_b can share their belief maps this step.

        Two conditions must both hold:
        1. Euclidean distance ≤ COMM_RANGE (parameter.py).
        2. Line-of-sight: no solid wall on the direct path between them,
           OR at least one free relay cell within COMM_CORNER_CELLS of
           agent_a (or agent_b) that has clear LOS to the other agent.
           This allows communication around corners (WiFi reflection)
           while blocking communication through solid walls.

        The LOS check runs on agent_a's current belief map.
        Around-corner relay points are checked in 8 directions.
        Total cost: ≤ 17 Bresenham line checks (~1 µs).
        """
        pos_a = self.positions[agent_a]
        pos_b = self.positions[agent_b]

        # 1. Distance gate
        if np.linalg.norm(pos_a - pos_b) > self._comm_range_cells:
            return False

        # 2. Build map_info from agent_a's belief (LOS on known map)
        belief   = self.beliefs[agent_a]
        map_info = MapInfo(belief, self.map_origin_x, self.map_origin_y, CELL_SIZE)
        world_a  = self._cell_to_world(pos_a)
        world_b  = self._cell_to_world(pos_b)

        # Direct line-of-sight
        if not check_collision(world_a, world_b, map_info):
            return True

        # Around-corner: try relay points in 8 directions near each agent.
        # A relay point R allows communication if R is free AND has clear
        # LOS to both A and B (signal bounces off the corner).
        step = COMM_CORNER_CELLS * CELL_SIZE
        H, W = belief.shape
        for anchor_world, other_world in [(world_a, world_b), (world_b, world_a)]:
            for dx, dy in [(-step, 0), (step, 0), (0, -step), (0, step),
                           (-step, -step), (-step, step), (step, -step), (step, step)]:
                relay = anchor_world + np.array([dx, dy])
                rx = round((relay[0] - self.map_origin_x) / CELL_SIZE)
                ry = round((relay[1] - self.map_origin_y) / CELL_SIZE)
                if not (0 <= rx < W and 0 <= ry < H):
                    continue
                if belief[ry, rx] != FREE:
                    continue
                if (not check_collision(relay, anchor_world, map_info) and
                        not check_collision(relay, other_world, map_info)):
                    return True

        return False

    # ------------------------------------------------------------------
    # Graph sharing helpers
    # ------------------------------------------------------------------
    def _merge_graphs(self, agent_a, agent_b):
        """
        Bidirectional graph merge when two agents communicate.

        Each agent receives the most-explored version of every node the other
        has discovered.  "Most explored" = lower utility (fewer remaining
        frontiers) or visited=1.  This prevents redundant revisiting: if B has
        already exhausted a node, A learns it is spent before physically going
        there.

        Nodes that exist only in one agent's graph are COPIED into the other so
        that, when the dst robot later reaches that area, the node is already
        present with the correct visited/utility state (update_graph finds an
        existing entry and updates rather than creating a fresh one).
        """
        self._merge_nodes_one_way(
            self.node_managers[agent_a],
            self.node_managers[agent_b],
        )
        self._merge_nodes_one_way(
            self.node_managers[agent_b],
            self.node_managers[agent_a],
        )

    def _merge_nodes_one_way(self, nm_dst, nm_src):
        """
        Copy knowledge from nm_src into nm_dst.

        For common nodes: replace with the more-explored version:
          - visited=1 beats visited=0
          - among equal visited flags: lower utility wins (already exhausted area)
          - tie-break: higher last_visit_time (fresher information)

        For nodes only in nm_src: insert a full copy into nm_dst so that future
        graph updates in nm_dst can find (and preserve) the state rather than
        creating a fresh unvisited node.
        """
        for entry in list(nm_src.nodes_dict):
            src = entry.data
            key = (float(src.coords[0]), float(src.coords[1]))
            dst_entry = nm_dst.nodes_dict.find(key)

            if dst_entry is not None:
                dst = dst_entry.data
                # Decide which node is "more explored":
                #   visited=1 > visited=0; then lower utility; then fresher visit
                src_score = (src.visited, -src.utility, src.last_visit_time)
                dst_score = (dst.visited, -dst.utility, dst.last_visit_time)
                if src_score > dst_score:
                    dst.visited              = src.visited
                    dst.last_visit_time      = src.last_visit_time
                    dst.utility              = src.utility
                    dst.observable_frontiers = set(src.observable_frontiers)
                    dst.frontier_distribution = src.frontier_distribution.copy()
                    dst.need_update_neighbor = src.need_update_neighbor
            else:
                # Node exists only in src — copy into dst graph
                new_node = Node.__new__(Node)
                new_node.coords               = src.coords.copy()
                new_node.utility_range        = src.utility_range
                new_node.utility              = src.utility
                new_node.visited              = src.visited
                new_node.last_visit_time      = src.last_visit_time
                new_node.prob_occupied        = 0.0
                new_node.frontier_distribution = src.frontier_distribution.copy()
                new_node.observable_frontiers  = set(src.observable_frontiers)
                new_node.neighbor_matrix      = src.neighbor_matrix.copy()
                new_node.neighbor_list        = [np.array(c) for c in src.neighbor_list]
                new_node.need_update_neighbor = src.need_update_neighbor
                nm_dst.nodes_dict.insert(point=key, data=new_node)

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------
    def _cell_to_world(self, cell_pos):
        return np.array([
            cell_pos[0] * CELL_SIZE + self.map_origin_x,
            cell_pos[1] * CELL_SIZE + self.map_origin_y,
        ])

    def _world_to_cell(self, world_pos):
        return np.array([
            int(round((world_pos[0] - self.map_origin_x) / CELL_SIZE)),
            int(round((world_pos[1] - self.map_origin_y) / CELL_SIZE)),
        ])

    # ------------------------------------------------------------------
    # Spawn helper
    # ------------------------------------------------------------------
    def _sample_cluster_spawn(self):
        """
        Spawn robots inside the designated spawn zone (brightest square on the
        map, raw value 208 in the original PNG).

        Falls back to a random free cell if the spawn zone has fewer than
        N_AGENTS valid cells (should never happen with the standard 25×25 zone).
        """
        spawn_yx = np.argwhere(self._spawn_mask)
        if len(spawn_yx) >= N_AGENTS:
            chosen = spawn_yx[np.random.choice(len(spawn_yx), N_AGENTS, replace=False)]
            return {
                a: np.array([chosen[i, 1], chosen[i, 0]])
                for i, a in enumerate(self.agents)
            }

        # Fallback: any free cell
        free_yx = np.argwhere(self.ground_truth == FREE)
        chosen  = free_yx[np.random.choice(len(free_yx), N_AGENTS, replace=False)]
        return {
            a: np.array([chosen[i, 1], chosen[i, 0]])
            for i, a in enumerate(self.agents)
        }

    # ------------------------------------------------------------------
    # Misc helpers
    # ------------------------------------------------------------------
    def _explored_rate(self, agent):
        return np.sum(self.beliefs[agent] == FREE) / self._total_free

    def _load_map(self, episode_index):
        # Numeric sort so index 37 → '38.png', not '43.png' (lexicographic artefact).
        map_list  = sorted(
            [f for f in os.listdir(self.map_dir) if f.endswith(".png")],
            key=lambda f: int(os.path.splitext(f)[0]),
        )
        fname     = map_list[episode_index % len(map_list)]
        path      = os.path.join(self.map_dir, fname)
        self.current_map_file = fname          # expose for logging / reproducibility
        raw       = io.imread(path, as_gray=True)
        if raw.max() <= 1.0:
            raw = (raw * 255).round()
        raw        = block_reduce(raw.astype(int), 2, np.min)
        # Spawn zone: brightest pixels (value 208 in original maps = 25×25 marked square).
        # Extract before binarizing so the distinction isn't lost.
        spawn_mask = (raw >= raw.max()) & (raw > 150)
        free_mask  = (raw > 150) | ((raw >= 50) & (raw <= 80))
        return (free_mask * (FREE - OCCUPIED) + OCCUPIED).astype(np.int32), spawn_mask
