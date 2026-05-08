"""
Per-agent exploration graph (NodeManager + Node).

Each robot owns one NodeManager.  Graphs are NEVER shared between agents in
the MAPPO baseline — rendezvous-based belief merging is the planned ToM
extension.

Key concepts
------------
Nodes
    Graph nodes are placed on a global grid aligned to NODE_RESOLUTION (4 m).
    Because all agents use the same grid, their graphs converge to the same
    node positions as exploration proceeds.

Edges
    Two nodes are connected if the straight-line segment between them is
    collision-free (Bresenham check on the belief map).  Edges are
    established lazily: ``need_update_neighbor`` triggers ``update_neighbor_nodes``
    only when the robot is close enough to observe the neighbourhood.

Spatial index
    A QuadTree (``utils/quads.py``) provides O(log N) insert, find, and
    nearest-neighbour queries over world coordinates.

Observation interface  (called every step)
------------------------------------------
``get_graph_obs_pyg``
    Returns a ``torch_geometric.data.Data`` object for the FULL graph
    (variable N nodes, directed edge list).  This is the primary input to
    the GAT encoder.  Also computes the MARVEL-inspired *guidepost* feature
    (feature[6]) via Dijkstra + A* to the nearest reachable frontier.

``get_local_obs``
    Compact K+1-token observation (current node + K neighbours).  Not used
    in training; kept as a lightweight alternative for debugging.

``get_graph_arrays``
    Returns dense NumPy arrays for the full graph.  Used ONLY by the
    evaluation renderer and pathfinding utilities — never fed to the model.

Pathfinding
-----------
Both ``dijkstra`` and ``a_star`` use a min-heap (heapq) for O(E log V)
complexity.  All node keys are ``(float, float)`` tuples for safe hashing.
"""
import heapq
import math
import numpy as np
import torch
from torch_geometric.data import Data
from parameter import (
    NODE_INPUT_DIM, N_FRONTIER_BINS, K_SIZE, NODE_RESOLUTION, NUM_NODE_NEIGHBORS,
    SENSOR_RANGE, UTILITY_RANGE, MIN_UTILITY, UPDATING_MAP_SIZE,
    FRONTIER_CELL_SIZE, MAX_EPISODE_STEP,
)
from utils.utils import check_collision, get_updating_node_coords, is_frontier
import utils.quads as quads

# Fixed normaliser for utility: approximate max frontier count reachable from
# one node (circumference of the utility disc sampled at FRONTIER_CELL_SIZE).
_MAX_UTILITY = max(2.0 * math.pi * UTILITY_RANGE / FRONTIER_CELL_SIZE, 1.0)
_HALF_MAP    = UPDATING_MAP_SIZE / 2.0


class NodeManager:
    """
    Per-agent graph of exploration nodes backed by a QuadTree spatial index.

    The graph grows incrementally: new nodes are discovered when the robot
    scans previously unknown areas.  Frontier utilities and neighbour edges
    are refreshed lazily (only near the robot) to keep per-step cost bounded.

    Workflow per step (called from env.py)
    --------------------------------------
    1. ``update_graph(robot_location, frontiers, updating_map_info,
                       map_info, current_time)``
       Discover new nodes in the local window, refresh frontier counts,
       and wire up neighbour edges for nodes near the robot.

    2. ``get_graph_obs_pyg(robot_location, other_locations, current_time)``
       Build the PyG Data object for the GAT encoder.  Computes guidepost
       feature (Dijkstra + A*).  Returns also ``nbr_coords_world`` (world
       coordinates of K neighbours — used by env.py to decode actions).

    3. (rendering only) ``get_graph_arrays(...)``
       Dense NumPy arrays for the full graph — NOT fed to the model.
    """

    def __init__(self, sensor_range, agent_id=0, utility_range=None):
        self.nodes_dict    = quads.QuadTree((0, 0), 1000, 1000)
        self.agent_id      = agent_id
        self.sensor_range  = sensor_range
        self.utility_range = utility_range if utility_range is not None else 0.9 * sensor_range

    # ------------------------------------------------------------------
    # QuadTree helpers
    # ------------------------------------------------------------------
    def check_node_exist(self, coords):
        """Return the QuadTree entry at ``coords`` or None."""
        return self.nodes_dict.find((coords[0], coords[1]))

    def add_node(self, coords, frontiers, updating_map_info, current_time=0):
        node = Node(coords, frontiers, updating_map_info, self.utility_range)
        self.nodes_dict.insert(point=(coords[0], coords[1]), data=node)
        return node

    def remove_node(self, node):
        for neighbor_coords in node.neighbor_list[1:]:
            neighbor = self.nodes_dict.find(neighbor_coords)
            if neighbor is not None:
                neighbor.data.neighbor_list.remove(node.coords.tolist())
        self.nodes_dict.remove(node.coords.tolist())

    # ------------------------------------------------------------------
    # Graph update — O(|window_nodes|) per step
    # ------------------------------------------------------------------
    def update_graph(self, robot_location, frontiers, updating_map_info, map_info, current_time=0):
        """
        Discover new nodes and refresh frontier/neighbour information.

        Called ONCE per step (after the LiDAR scan) by env._update_agent_graph.

        Parameters
        ----------
        robot_location   : (2,) world coords of the robot (metres)
        frontiers        : set of (x, y) world-coord tuples — current frontier cells
        updating_map_info: MapInfo for the local window (UPDATING_MAP_SIZE² around robot)
        map_info         : MapInfo for the full belief map
        current_time     : episode step counter (used for last_visit_time normalisation)
        """
        node_coords, _ = get_updating_node_coords(robot_location, updating_map_info)

        all_nodes = []
        for coords in node_coords:
            entry = self.check_node_exist(coords)
            if entry is None:
                node = self.add_node(coords, frontiers, updating_map_info, current_time)
            else:
                node = entry.data
                far  = np.linalg.norm(node.coords - robot_location) > 2 * self.sensor_range
                if node.utility > 0 and not far:
                    node.update_observable_frontiers(frontiers, updating_map_info, map_info)
            all_nodes.append(node)

        for node in all_nodes:
            close = np.linalg.norm(node.coords - robot_location) < self.sensor_range + NODE_RESOLUTION
            if node.need_update_neighbor and close:
                node.update_neighbor_nodes(updating_map_info, self.nodes_dict)

    # ------------------------------------------------------------------
    # Local observation — O(K), NOT used during training
    # ------------------------------------------------------------------
    def get_local_obs(self, robot_location, other_locations=None, current_time=0):
        """
        Compact K+1-token observation: current node + K immediate neighbours.

        NOT called during training (env._get_obs uses get_graph_obs_pyg instead).
        Kept as a lightweight alternative for debugging / ablation studies.

        Note: feature[6] (guidepost) is always 0.0 here — this method does not
        run Dijkstra/A*.  If you need guidepost, call get_graph_obs_pyg.

        Parameters
        ----------
        robot_location  : (2,) world coords (metres)
        other_locations : list of (2,) world coords of other agents, or None
        current_time    : episode step (used for last_visit normalisation)

        Returns
        -------
        current_features  : (NODE_INPUT_DIM,)        float32
        neighbor_features : (K_SIZE, NODE_INPUT_DIM) float32 — zeros for padding
        neighbor_mask     : (K_SIZE,)                bool    — True = padding slot
        nbr_world_coords  : (K_SIZE, 2)              float64 — zeros for padding
        """
        # Nearest node to the robot
        candidates = self.nodes_dict.nearest_neighbors(robot_location.tolist(), 1)
        if not candidates:
            return (
                np.zeros(NODE_INPUT_DIM,          dtype=np.float32),
                np.zeros((K_SIZE, NODE_INPUT_DIM), dtype=np.float32),
                np.ones(K_SIZE,                    dtype=bool),
                np.zeros((K_SIZE, 2),              dtype=np.float64),
            )

        curr_node = candidates[0].data

        # Which world coords have another agent present (nearest node snap)
        occupied = set()
        if other_locations:
            for loc in other_locations:
                hit = self.nodes_dict.find((loc[0], loc[1]))
                if hit is not None:
                    c = hit.data.coords
                    occupied.add((c[0], c[1]))

        def _feat(node):
            x_rel  = (node.coords[0] - curr_node.coords[0]) / (_HALF_MAP + 1e-8)
            y_rel  = (node.coords[1] - curr_node.coords[1]) / (_HALF_MAP + 1e-8)
            util   = min(node.utility / _MAX_UTILITY, 1.0)
            vis    = float(node.visited)
            lv     = node.last_visit_time / max(current_time, 1)
            occ    = 1.0 if (node.coords[0], node.coords[1]) in occupied else 0.0
            return np.array([x_rel, y_rel, util, vis, lv, occ, 0.0], dtype=np.float32)

        curr_feat         = _feat(curr_node)
        neighbor_features = np.zeros((K_SIZE, NODE_INPUT_DIM), dtype=np.float32)
        neighbor_mask     = np.ones(K_SIZE,                    dtype=bool)
        nbr_world_coords  = np.zeros((K_SIZE, 2),              dtype=np.float64)

        # neighbor_list[0] is self; [1:] are actual neighbours
        for k, nbr_coords in enumerate(curr_node.neighbor_list[1:K_SIZE + 1]):
            entry = self.nodes_dict.find((nbr_coords[0], nbr_coords[1]))
            if entry is not None:
                neighbor_features[k] = _feat(entry.data)
                neighbor_mask[k]     = False
                nbr_world_coords[k]  = entry.data.coords

        return curr_feat, neighbor_features, neighbor_mask, nbr_world_coords

    # ------------------------------------------------------------------
    # Full graph observation as PyG Data — primary model interface
    # ------------------------------------------------------------------
    def get_graph_obs_pyg(self, robot_location, other_locations=None, current_time=0):
        """
        Build a PyG Data object for the FULL current exploration graph.

        This is the primary observation method called by env._get_obs every step.
        Coordinates in ``x`` are relative to the current node (translation-invariant).

        Guidepost feature (x[:, 6])
        ---------------------------
        1. Lazy Dijkstra from the current node → distances to all reachable nodes.
        2. Find the nearest node with utility > 0 (= reachable frontier).
        3. A* from current node to that frontier → optimal path as a set of coords.
        4. Nodes on the path receive feature[6] = 1.0.
        This guides the policy toward distant frontiers when the local neighbourhood
        has no directly visible frontiers (all utility = 0).

        Parameters
        ----------
        robot_location  : (2,) world coords (metres)
        other_locations : list of (2,) world coords of other agents, or None
        current_time    : episode step (for last_visit normalisation)

        Returns
        -------
        data : torch_geometric.data.Data
            x                 (N, 7)   float32 — node features (relative coords)
            edge_index        (2, E)   long    — directed edges (both directions)
            curr_idx          scalar   long    — index of current node in x
            curr_nbr_indices  (K=8,)   long    — neighbour local indices (-1 = pad)
            curr_nbr_mask     (K=8,)   bool    — True = padding slot

        nbr_coords_world : (K, 2) float64 — world coords of K neighbours (env.py
                           uses these to decode action → movement target)
        nbr_mask         : (K,) bool — True = padding
        """
        nodes_list = list(self.nodes_dict)
        N = len(nodes_list)

        # Fallback: empty graph (should not happen after first sensor update)
        if N == 0:
            data = Data(
                x=torch.zeros((1, NODE_INPUT_DIM), dtype=torch.float32),
                edge_index=torch.zeros((2, 0), dtype=torch.long),
                curr_idx=torch.tensor(0, dtype=torch.long),
                curr_nbr_indices=torch.full((K_SIZE,), -1, dtype=torch.long),
                curr_nbr_mask=torch.ones(K_SIZE, dtype=torch.bool),
            )
            return data, np.zeros((K_SIZE, 2)), np.ones(K_SIZE, dtype=bool)

        coord_to_idx = {
            (entry.data.coords[0], entry.data.coords[1]): i
            for i, entry in enumerate(nodes_list)
        }

        # Find current node (nearest graph node to robot)
        nearest_entry = self.nodes_dict.nearest_neighbors(robot_location.tolist(), 1)[0]
        curr_node     = nearest_entry.data
        curr_idx      = coord_to_idx[(curr_node.coords[0], curr_node.coords[1])]

        # Which nodes have another agent present
        occupied = set()
        if other_locations:
            for loc in other_locations:
                hit = self.nodes_dict.find((loc[0], loc[1]))
                if hit is not None:
                    c = hit.data.coords
                    occupied.add((c[0], c[1]))

        max_time = max(current_time, 1)

        # Node features — layout: [0:6] scalars, [6:42] frontier_distribution, [42] guidepost
        node_feats = np.zeros((N, NODE_INPUT_DIM), dtype=np.float32)
        for i, entry in enumerate(nodes_list):
            node   = entry.data
            x_rel  = (node.coords[0] - curr_node.coords[0]) / (_HALF_MAP + 1e-8)
            y_rel  = (node.coords[1] - curr_node.coords[1]) / (_HALF_MAP + 1e-8)
            util   = min(node.utility / _MAX_UTILITY, 1.0)
            vis    = float(node.visited)
            lv     = node.last_visit_time / max_time
            occ    = 1.0 if (node.coords[0], node.coords[1]) in occupied else 0.0
            node_feats[i, :6]  = [x_rel, y_rel, util, vis, lv, occ]
            node_feats[i, 6:14] = node.frontier_distribution   # 8-bin direction PMF (45° each)

        # Feature 14 — guidepost (MARVEL-style)
        # Dijkstra from current node finds the nearest frontier by graph distance.
        # A* then plans the path to it.  Nodes on that path are marked guidepost=1
        # so the policy can follow the planned route when no frontier is directly
        # visible (utility=0 in the local neighbourhood).
        start_key = (curr_node.coords[0], curr_node.coords[1])
        dist_dict, _ = self.dijkstra(start_key)

        nearest_frontier_key = None
        nearest_dist         = 1e8
        for key, d in dist_dict.items():
            entry = self.nodes_dict.find(key)
            if entry is not None and entry.data.utility > 0 and d < nearest_dist:
                nearest_dist         = d
                nearest_frontier_key = key

        # Fallback: if no frontier is reachable via graph (e.g. separated by an
        # unexplored gap), find the closest one in the full graph by Euclidean
        # distance so we can still set a directional guidepost.
        connected_frontier_found = nearest_frontier_key is not None
        if not connected_frontier_found:
            nearest_dist = 1e8
            for entry in nodes_list:
                if entry.data.utility > 0:
                    d = math.hypot(
                        entry.data.coords[0] - curr_node.coords[0],
                        entry.data.coords[1] - curr_node.coords[1],
                    )
                    if d < nearest_dist:
                        nearest_dist         = d
                        nearest_frontier_key = (
                            float(entry.data.coords[0]),
                            float(entry.data.coords[1]),
                        )

        if nearest_frontier_key is not None:
            path, cost = self.a_star(curr_node.coords,
                                     np.array(nearest_frontier_key))
            if cost < 1e8:
                # Connected path — mark every node on it
                path_set = set(path)
                for i, entry in enumerate(nodes_list):
                    c = (float(entry.data.coords[0]), float(entry.data.coords[1]))
                    if c in path_set:
                        node_feats[i, 14] = 1.0
            else:
                # Disconnected: guide toward the reachable node most aligned with
                # the direction to the target frontier
                target    = np.array(nearest_frontier_key)
                direction = target - curr_node.coords
                d_norm    = math.hypot(direction[0], direction[1])
                if d_norm > 0:
                    direction = direction / d_norm
                    best_score, best_i = -2.0, -1
                    for i, entry in enumerate(nodes_list):
                        key = (float(entry.data.coords[0]),
                               float(entry.data.coords[1]))
                        if key not in dist_dict:
                            continue   # not reachable from current node
                        to   = entry.data.coords - curr_node.coords
                        dist_to = math.hypot(to[0], to[1])
                        if dist_to < 0.1:
                            continue
                        score = (to[0] * direction[0] + to[1] * direction[1]) / dist_to
                        if score > best_score:
                            best_score, best_i = score, i
                    if best_i >= 0:
                        node_feats[best_i, 14] = 1.0

        # Feature 15 — agent identity (constant across all nodes).
        # Breaks observation symmetry: robot_0 sees 0.0, robot_1 sees 1.0.
        # The policy can learn asymmetric exploration roles without any other change.
        node_feats[:, 15] = float(self.agent_id)

        # Edge index — add both directions for each undirected edge
        src_list, dst_list = [], []
        for i, entry in enumerate(nodes_list):
            for nbr_c in entry.data.neighbor_list[1:]:  # skip self (index 0)
                j = coord_to_idx.get((nbr_c[0], nbr_c[1]))
                if j is not None:
                    src_list.append(i)
                    dst_list.append(j)

        if src_list:
            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)

        # Current node's K neighbours for PointerHead + env action decoding
        curr_nbr_indices  = np.full(K_SIZE, -1, dtype=np.int64)
        nbr_mask          = np.ones(K_SIZE, dtype=bool)
        nbr_coords_world  = np.zeros((K_SIZE, 2), dtype=np.float64)

        for k, nbr_c in enumerate(curr_node.neighbor_list[1:K_SIZE + 1]):
            j = coord_to_idx.get((nbr_c[0], nbr_c[1]))
            if j is not None:
                curr_nbr_indices[k] = j
                nbr_mask[k]         = False
                nbr_coords_world[k] = nbr_c

        data = Data(
            x=torch.from_numpy(node_feats),
            edge_index=edge_index,
            curr_idx=torch.tensor(curr_idx, dtype=torch.long),
            curr_nbr_indices=torch.from_numpy(curr_nbr_indices),
            curr_nbr_mask=torch.from_numpy(nbr_mask),
        )
        return data, nbr_coords_world, nbr_mask

    # ------------------------------------------------------------------
    # Full graph arrays — rendering and pathfinding only, NOT the model
    # ------------------------------------------------------------------
    def get_graph_arrays(self, robot_location, other_locations=None, current_time=0):
        """
        Dense NumPy arrays for the full graph.

        Used ONLY by the evaluation renderer (evaluate.py) and for debugging.
        NOT fed to the neural network (which uses get_graph_obs_pyg instead).
        Note: node_features has 6 columns (no guidepost) — this is intentional,
        as the renderer does not need the guidepost feature.

        Returns
        -------
        coords        : (N, 2)    float64 — world coordinates of all N nodes
        node_features : (N, 6)    float32 — normalised features (no guidepost)
        adj_matrix    : (N, N)    int     — 0 = edge exists, 1 = no edge
        current_index : int               — index of the node nearest to robot
        neighbor_idx  : (K,)      int     — indices of connected neighbours
        """
        nodes_list   = list(self.nodes_dict)
        N            = len(nodes_list)
        all_coords   = np.empty((N, 2),    dtype=np.float64)
        utility      = np.zeros(N)
        visited      = np.zeros(N)
        last_visit   = np.zeros(N)
        prob_occ     = np.zeros(N)
        adj_matrix   = np.ones((N, N),     dtype=int)
        coord_to_idx = {}

        for i, entry in enumerate(nodes_list):
            node           = entry.data
            c              = node.coords
            all_coords[i]  = c
            coord_to_idx[c[0] + c[1] * 1j] = i
            utility[i]     = node.utility
            visited[i]     = node.visited
            last_visit[i]  = node.last_visit_time
            prob_occ[i]    = node.prob_occupied

        for i, entry in enumerate(nodes_list):
            for nbr in entry.data.neighbor_list:
                j = coord_to_idx.get(nbr[0] + nbr[1] * 1j)
                if j is not None:
                    adj_matrix[i, j] = 0

        max_time    = max(current_time, 1)
        max_x       = max(all_coords[:, 0].max(), 1e-8)
        max_y       = max(all_coords[:, 1].max(), 1e-8)

        node_features = np.stack([
            all_coords[:, 0] / max_x,
            all_coords[:, 1] / max_y,
            utility   / max(_MAX_UTILITY, 1),
            visited.astype(float),
            last_visit / max_time,
            prob_occ,
        ], axis=1).astype(np.float32)

        nearest       = self.nodes_dict.nearest_neighbors(robot_location.tolist(), 1)[0].data.coords
        current_index = coord_to_idx[nearest[0] + nearest[1] * 1j]
        neighbor_idx  = np.argwhere(adj_matrix[current_index] == 0).reshape(-1)

        if other_locations is not None:
            for loc in other_locations:
                entry = self.nodes_dict.find((loc[0], loc[1]))
                if entry is not None:
                    c   = entry.data.coords
                    idx = coord_to_idx.get(c[0] + c[1] * 1j)
                    if idx is not None:
                        node_features[idx, 5] = 1.0

        return all_coords, node_features, adj_matrix, current_index, neighbor_idx

    # ------------------------------------------------------------------
    # Pathfinding
    # ------------------------------------------------------------------
    def dijkstra(self, start):
        """
        Lazy Dijkstra with a min-heap.  O(E log V) instead of O(V²).
        Only reachable nodes appear in the returned dicts.
        """
        start_key = (float(start[0]), float(start[1]))
        dist = {start_key: 0.0}
        prev = {start_key: None}
        heap = [(0.0, start_key)]

        while heap:
            d, u = heapq.heappop(heap)
            if d > dist.get(u, float("inf")):
                continue                          # stale entry
            entry = self.nodes_dict.find(u)
            if entry is None:
                continue
            for nbr in entry.data.neighbor_list[1:]:  # skip self at index 0
                v    = (float(nbr[0]), float(nbr[1]))
                cost = math.hypot(nbr[0] - u[0], nbr[1] - u[1])
                alt  = d + cost
                if alt < dist.get(v, float("inf")):
                    dist[v] = alt
                    prev[v] = u
                    heapq.heappush(heap, (alt, v))

        return dist, prev

    def dijkstra_path(self, dist, prev, end):
        key = (float(end[0]), float(end[1]))
        if key not in dist:
            return [], 1e8
        path, node = [], key
        while prev.get(node) is not None:
            path.append(node)
            node = prev[node]
        path.reverse()
        return path, float(np.round(dist[key], 2))

    def a_star(self, start, destination, boundary=None, max_dist=None):
        """
        A* pathfinding with a min-heap.  O(E log V) instead of O(V²).

        Fixes vs. old implementation:
        - heapq replaces min() on open_set (O(log V) vs O(V) per step)
        - neighbor_list[1:] skips the self-reference at index 0
        - all node keys are (float, float) tuples — safe for dict/set hashing
        - nbr.tolist() bug removed (was returning a list, not a tuple)
        """
        if not self.check_node_exist(start) or not self.check_node_exist(destination):
            return [], 1e8

        start_key = (float(start[0]),       float(start[1]))
        dest_key  = (float(destination[0]), float(destination[1]))

        if start_key == dest_key:
            return [dest_key], 0.0

        def h(a, b): return math.hypot(a[0] - b[0], a[1] - b[1])

        g       = {start_key: 0.0}
        parents = {start_key: None}
        closed  = set()
        heap    = [(h(start_key, dest_key), 0.0, start_key)]

        while heap:
            _, cost, n = heapq.heappop(heap)
            if n in closed:
                continue
            closed.add(n)

            if max_dist is not None and cost > max_dist:
                return [], 1e8

            if n == dest_key:
                path, cur = [], n
                while parents[cur] is not None:
                    path.append(cur)
                    cur = parents[cur]
                path.reverse()
                return path, float(np.round(cost, 2))

            node = self.nodes_dict.find(n).data
            for nbr in node.neighbor_list[1:]:          # skip self at index 0
                v = (float(nbr[0]), float(nbr[1]))
                if v in closed:
                    continue
                if self.nodes_dict.find(v) is None:
                    continue
                if boundary is not None:
                    if not (boundary[0] < v[0] < boundary[2]
                            and boundary[1] < v[1] < boundary[3]):
                        continue
                new_g = cost + math.hypot(v[0] - n[0], v[1] - n[1])
                if new_g < g.get(v, float("inf")):
                    g[v]       = new_g
                    parents[v] = n
                    heapq.heappush(heap, (new_g + h(v, dest_key), new_g, v))

        return [], 1e8


# ----------------------------------------------------------------------

class Node:
    """
    A single node in the per-agent exploration graph.

    Attributes
    ----------
    coords          : (2,) ndarray — world position (x, y) in metres
    utility         : int — number of frontier cells observable from here;
                      set to 0 if ≤ MIN_UTILITY (node is treated as inactive)
    visited         : int (0 or 1) — whether this agent has visited this node
    last_visit_time : int — episode step of last visit (0 = never)
    prob_occupied   : float — estimated probability that another agent is here;
                      currently set by get_graph_obs_pyg when the other agent's
                      position snaps to this node
    observable_frontiers : set of (x, y) tuples — frontier coords visible here
    neighbor_list   : list — index 0 = self.coords; indices 1..K = connected nodes
    neighbor_matrix : (3, 3) ndarray — -1=unknown, 1=connected, tracks which
                      grid slots have been checked for edges
    need_update_neighbor : bool — True until all neighbours are resolved or node
                           is marked visited
    """

    def __init__(self, coords, frontiers, updating_map_info, utility_range):
        self.coords          = coords
        self.utility_range   = utility_range
        self.utility         = 0
        self.visited         = 0
        self.last_visit_time = 0
        self.prob_occupied   = 0.0

        self.frontier_distribution = np.zeros(36, dtype=np.float32)
        self.observable_frontiers  = self._init_frontiers(frontiers, updating_map_info)
        self.frontier_distribution = self._compute_frontier_distribution()
        self.neighbor_matrix       = -np.ones((NUM_NODE_NEIGHBORS, NUM_NODE_NEIGHBORS))
        self.neighbor_list         = [self.coords]   # index 0 = self
        self.need_update_neighbor  = True

    def _init_frontiers(self, frontiers, updating_map_info):
        if len(frontiers) == 0:
            return set()
        arr      = np.array(list(frontiers)).reshape(-1, 2)
        in_range = arr[np.linalg.norm(arr - self.coords, axis=1) < self.utility_range]
        result   = set()
        for pt in in_range:
            if not check_collision(self.coords, pt, updating_map_info):
                result.add((pt[0], pt[1]))
        self.utility = len(result)
        if self.utility <= MIN_UTILITY:
            self.utility = 0
            return set()
        return result

    def _compute_frontier_distribution(self):
        """8-bin PMF of frontier directions (45° per bin, [0°, 360°)).

        8 bins align with the 8 K_SIZE=8 neighbour directions on the 3×3 grid
        (N=0°, NE=45°, E=90°, SE=135°, S=180°, SW=225°, W=270°, NW=315°).
        Each bin value = fraction of observable frontiers in that 45° sector.
        Normalised to sum=1 when frontiers exist, all-zeros otherwise.
        """
        dist = np.zeros(N_FRONTIER_BINS, dtype=np.float32)
        if not self.observable_frontiers:
            return dist
        arr    = np.array(list(self.observable_frontiers), dtype=np.float64)
        angles = np.degrees(np.arctan2(arr[:, 1] - self.coords[1],
                                       arr[:, 0] - self.coords[0])) % 360.0
        bins   = (angles / (360.0 / N_FRONTIER_BINS)).astype(np.int32) % N_FRONTIER_BINS
        np.add.at(dist, bins, 1.0)
        dist /= dist.sum()   # normalise to PMF
        return dist

    def update_observable_frontiers(self, frontiers, updating_map_info, map_info):
        stale = [f for f in self.observable_frontiers if not is_frontier(np.array(f), map_info)]
        for f in stale:
            self.observable_frontiers.discard(f)

        new = frontiers - self.observable_frontiers
        if new:
            arr      = np.array(list(new)).reshape(-1, 2)
            in_range = arr[np.linalg.norm(arr - self.coords, axis=1) < self.utility_range]
            for pt in in_range:
                if not check_collision(self.coords, pt, updating_map_info):
                    self.observable_frontiers.add((pt[0], pt[1]))

        self.utility = len(self.observable_frontiers)
        if self.utility <= MIN_UTILITY:
            self.utility = 0
            self.observable_frontiers = set()
            self.need_update_neighbor = False
        self.frontier_distribution = self._compute_frontier_distribution()

    def update_neighbor_nodes(self, updating_map_info, nodes_dict):
        ci = self.neighbor_matrix.shape[0] // 2
        for i in range(self.neighbor_matrix.shape[0]):
            for j in range(self.neighbor_matrix.shape[1]):
                if self.neighbor_matrix[i, j] != -1:
                    continue
                if i == ci and j == ci:
                    self.neighbor_matrix[i, j] = 1
                    continue
                nbr_coords = np.array([
                    round(self.coords[0] + (i - ci) * NODE_RESOLUTION, 1),
                    round(self.coords[1] + (j - ci) * NODE_RESOLUTION, 1),
                ])
                entry = nodes_dict.find((nbr_coords[0], nbr_coords[1]))
                if entry is None:
                    continue
                if not check_collision(self.coords, nbr_coords, updating_map_info):
                    self.neighbor_matrix[i, j] = 1
                    self.neighbor_list.append(nbr_coords)
                    mi, mj = ci + (ci - i), ci + (ci - j)
                    entry.data.neighbor_matrix[mi, mj] = 1
                    entry.data.neighbor_list.append(self.coords)

        if self.utility == 0 or (-1) not in self.neighbor_matrix:
            self.need_update_neighbor = False

    def set_visited(self, current_time=0):
        self.visited         = 1
        self.last_visit_time = current_time
        self.need_update_neighbor = False
