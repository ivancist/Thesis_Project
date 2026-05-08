"""
Map utilities: coordinate conversion, frontier detection, collision checking.

Key concepts
------------
MapInfo
    Lightweight container for a map array + its world-coordinate origin and
    cell size.  Passed around instead of a global to support local windows
    (the ``updating_map_info`` sub-crop used in node_manager.py).

Frontier
    A FREE cell adjacent to at least 2 and at most 7 UNKNOWN cells.
    - ≤ 1 unknown neighbour → too isolated, likely noise or map edge.
    - = 8 unknown neighbours → fully surrounded, not reachable from free space.
    ``get_frontier_in_map`` uses NumPy convolution-style padding to detect
    frontiers in O(H·W) without loops, then voxel-downsamples to
    FRONTIER_CELL_SIZE to reduce density.

check_collision
    Bresenham line algorithm on the belief map.  Returns True if any non-FREE
    cell is found along the segment [start, end].  Used in node_manager.py to
    validate candidate graph edges before adding them.

get_updating_node_coords
    Generates a regular grid of node candidates (spacing = NODE_RESOLUTION)
    inside the local window, then filters to only free, connected cells
    (connectivity determined via skimage.label on the belief map slice).
"""
import numpy as np
from skimage.morphology import label
from parameter import *


class MapInfo:
    def __init__(self, map, origin_x, origin_y, cell_size):
        self.map = map
        self.map_origin_x = origin_x
        self.map_origin_y = origin_y
        self.cell_size = cell_size

    def update(self, map, origin_x, origin_y):
        self.map = map
        self.map_origin_x = origin_x
        self.map_origin_y = origin_y


def get_cell_position_from_coords(coords, map_info):
    single = coords.size == 2
    coords = coords.reshape(-1, 2)
    cell_x = np.round((coords[:, 0] - map_info.map_origin_x) / map_info.cell_size).astype(int)
    cell_y = np.round((coords[:, 1] - map_info.map_origin_y) / map_info.cell_size).astype(int)
    result = np.stack((cell_x, cell_y), axis=-1)
    return result[0] if single else result


def get_coords_from_cell_position(cell_position, map_info):
    cell_position = cell_position.reshape(-1, 2)
    coords_x = cell_position[:, 0] * map_info.cell_size + map_info.map_origin_x
    coords_y = cell_position[:, 1] * map_info.cell_size + map_info.map_origin_y
    coords = np.round(np.stack((coords_x, coords_y), axis=-1), 1)
    return coords[0] if coords.shape[0] == 1 else coords


def get_free_and_connected_map(location, map_info):
    labeled = label(map_info.map == FREE, connectivity=2)
    cell = get_cell_position_from_coords(location, map_info)
    label_id = labeled[cell[1], cell[0]]
    return labeled == label_id


def get_updating_node_coords(location, updating_map_info, check_connectivity=True):
    x_min = updating_map_info.map_origin_x
    y_min = updating_map_info.map_origin_y
    x_max = x_min + (updating_map_info.map.shape[1] - 1) * CELL_SIZE
    y_max = y_min + (updating_map_info.map.shape[0] - 1) * CELL_SIZE

    def snap(v, res): return (v // res + 1) * res if v % res != 0 else v
    x_min = snap(x_min, NODE_RESOLUTION)
    y_min = snap(y_min, NODE_RESOLUTION)
    x_max = (x_max // NODE_RESOLUTION) * NODE_RESOLUTION
    y_max = (y_max // NODE_RESOLUTION) * NODE_RESOLUTION

    xs = np.arange(x_min, x_max + 0.1, NODE_RESOLUTION)
    ys = np.arange(y_min, y_max + 0.1, NODE_RESOLUTION)
    t1, t2 = np.meshgrid(xs, ys)
    nodes = np.around(np.vstack([t1.T.ravel(), t2.T.ravel()]).T, 1)

    free_connected_map = None
    if check_connectivity:
        free_connected_map = np.array(get_free_and_connected_map(location, updating_map_info))
        cells = get_cell_position_from_coords(nodes, updating_map_info).reshape(-1, 2)
        mask = free_connected_map[cells[:, 1], cells[:, 0]] == 1
    else:
        cells = get_cell_position_from_coords(nodes, updating_map_info).reshape(-1, 2)
        mask = updating_map_info.map[cells[:, 1], cells[:, 0]] == FREE

    return nodes[mask].reshape(-1, 2), free_connected_map


def get_frontier_in_map(map_info):
    H, W = map_info.map.shape
    unknown = (map_info.map == UNKNOWN).astype(int)
    unknown_pad = np.pad(unknown, 1, constant_values=0)

    neighbors = (
        unknown_pad[2:,  1:W+1] + unknown_pad[:H,  1:W+1] +
        unknown_pad[1:H+1, 2:] + unknown_pad[1:H+1, :W] +
        unknown_pad[:H,   2:] + unknown_pad[2:,   :W] +
        unknown_pad[2:,   2:] + unknown_pad[:H,   :W]
    )

    map_flat      = map_info.map.ravel()
    nbr_flat      = neighbors.ravel()
    free_mask     = map_flat == FREE
    frontier_mask = (nbr_flat > 1) & (nbr_flat < 8)
    indices       = np.where(free_mask & frontier_mask)[0]

    frontier_cells = np.stack([indices % W, indices // W], axis=1)
    frontier_coords = get_coords_from_cell_position(frontier_cells, map_info).reshape(-1, 2)

    if frontier_cells.shape[0] > 0 and FRONTIER_CELL_SIZE != CELL_SIZE:
        return _frontier_downsample(frontier_coords)
    return set(map(tuple, frontier_coords))


def _frontier_downsample(data, voxel_size=None):
    if voxel_size is None:
        voxel_size = FRONTIER_CELL_SIZE
    voxel_idx = (data / voxel_size).astype(int)
    voxel_dict = {}
    for i, point in enumerate(data):
        key = tuple(voxel_idx[i])
        if key not in voxel_dict:
            voxel_dict[key] = point
        else:
            center   = np.array(key) * voxel_size
            d_new    = point - center
            d_old    = voxel_dict[key] - center
            if d_new @ d_new < d_old @ d_old:
                voxel_dict[key] = point
    return set(map(tuple, voxel_dict.values()))


def is_frontier(location, map_info):
    cell = get_cell_position_from_coords(location, map_info)
    if map_info.map[cell[1], cell[0]] != FREE:
        return False
    r0, r1 = max(cell[1]-1, 0), min(cell[1]+2, map_info.map.shape[0])
    c0, c1 = max(cell[0]-1, 0), min(cell[0]+2, map_info.map.shape[1])
    n = np.sum(map_info.map[r0:r1, c0:c1] == UNKNOWN)
    return 1 < n < 8


def check_collision(start, end, map_info):
    start_cell = get_cell_position_from_coords(np.array(start), map_info)
    end_cell   = get_cell_position_from_coords(np.array(end),   map_info)
    m = map_info.map
    x0, y0 = int(start_cell[0]), int(start_cell[1])
    x1, y1 = int(end_cell[0]),   int(end_cell[1])

    dx, dy = abs(x1 - x0), abs(y1 - y0)
    x, y = x0, y0
    x_inc = 1 if x1 > x0 else -1
    y_inc = 1 if y1 > y0 else -1
    error = dx - dy
    dx2, dy2 = dx * 2, dy * 2

    while 0 <= x < m.shape[1] and 0 <= y < m.shape[0]:
        if x == x1 and y == y1:
            break
        if m[y, x] != FREE:
            return True
        if error > 0:
            x += x_inc
            error -= dy2
        else:
            y += y_inc
            error += dx2
    return False
