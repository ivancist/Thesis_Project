"""
Global constants shared across the entire TOM project.

Changing any value here affects the environment, model, and training
simultaneously — keep this file as the single source of truth.
"""

# ── Map representation ────────────────────────────────────────────────────────
FREE     = 255   # cell value for navigable space
OCCUPIED = 1     # cell value for walls/obstacles
UNKNOWN  = 127   # cell value for unexplored area

CELL_SIZE          = 0.4            # metres per cell (map resolution)
NODE_RESOLUTION    = 4.0            # metres between adjacent graph nodes
FRONTIER_CELL_SIZE = 2 * CELL_SIZE  # metres — frontier voxel downsampling

# ── Sensor ────────────────────────────────────────────────────────────────────
SENSOR_RANGE = 10  # LiDAR range in metres

# ── Exploration graph ─────────────────────────────────────────────────────────
# Nodes are placed on a regular grid (NODE_RESOLUTION spacing) in free space.
# Each node stores: position, frontier utility, visited flag, last-visit time,
# and an estimated probability that a teammate is currently at this node.

UTILITY_RANGE     = 0.9 * SENSOR_RANGE                       # frontier search radius per node (m)
MIN_UTILITY       = 1                                         # nodes with ≤ this many frontiers are inactive
UPDATING_MAP_SIZE = 4 * SENSOR_RANGE + 4 * NODE_RESOLUTION   # local map window used during graph updates

# Neighbour grid: a 3×3 kernel around each node gives at most 8 neighbours.
NUM_NODE_NEIGHBORS = 3                          # grid side length
K_SIZE             = NUM_NODE_NEIGHBORS ** 2 - 1  # = 8, excludes the node itself

# Node feature vector layout (NODE_INPUT_DIM = 16):
#   [0:6]  x_rel, y_rel, utility_norm, visited, last_visit_norm, prob_occupied
#   [6:14] frontier_distribution — 8-bin directional histogram (45° per bin).
#          Aligned with the 8 K_SIZE=8 neighbour directions (N,NE,E,SE,S,SW,W,NW).
#          Each bin = fraction of observable frontiers in that 45° sector.
#          Tells the policy *which neighbour direction* leads toward frontiers.
#   [14]   guidepost — 1.0 if this node lies on the A* path to the nearest
#          frontier, 0.0 otherwise (MARVEL-style long-range guidance signal).
#   [15]   agent_id — 0.0 for robot_0, 1.0 for robot_1 (constant across all nodes).
#          Breaks the observation symmetry so agents can learn different roles.
NODE_INPUT_DIM = 16
N_FRONTIER_BINS = 8   # 360° / 8 = 45° per bin, one per K_SIZE=8 neighbour direction

# ── Communication ────────────────────────────────────────────────────────────
# When two agents are within COMM_RANGE metres AND have line-of-sight (no wall
# on the direct line, or reachable via a corner relay), they merge their belief
# maps (each gets the union of what both have explored).
# Set COMM_RANGE = 0 to disable communication entirely.
COMM_RANGE        = 2 * SENSOR_RANGE  # 20.0 m — max distance for belief sharing
COMM_CORNER_CELLS = 2                 # relay radius in cells for around-corner LOS

# ── Agents ────────────────────────────────────────────────────────────────────
N_AGENTS = 2
VELOCITY = 1   # cells moved per simulation sub-step

# ── Episode ───────────────────────────────────────────────────────────────────
MAX_EPISODE_STEP = 128   # maximum steps before truncation
NUM_SIM_STEPS    = 5     # linear-interpolation sub-steps per graph-edge move (smooth GIF rendering)
TERMINAL_BONUS   = 10.0  # reward added when all frontiers are exhausted (natural episode end). Matches MARVEL's scale (10x previous value) for stronger credit assignment on successful exploration.
REVISIT_PENALTY  = 0.02  # per-step penalty when an agent moves to an already-visited node.