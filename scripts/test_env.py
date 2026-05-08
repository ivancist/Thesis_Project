"""
Visual test of TOMEnv.
Runs one episode with random actions, shows a progress bar,
and saves a GIF with belief maps + exploration graphs overlaid.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import imageio.v2 as imageio

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.env import TOMEnv
from parameter import FREE, OCCUPIED, UNKNOWN, N_AGENTS, CELL_SIZE, NUM_SIM_STEPS

# ── config ────────────────────────────────────────────────────────────
EPISODE_INDEX = 0
N_STEPS       = 128    # one full episode
RENDER_EVERY  = 1      # capture every step (sub-steps make GIF smooth)
GIF_FPS       = 15
OUT_DIR       = "gifs_test"
AGENT_COLORS  = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]

os.makedirs(OUT_DIR, exist_ok=True)

# ── belief map → RGB ──────────────────────────────────────────────────
_CMAP = {
    FREE:     np.array([245, 245, 245], dtype=np.uint8),
    OCCUPIED: np.array([ 40,  40,  40], dtype=np.uint8),
    UNKNOWN:  np.array([160, 160, 160], dtype=np.uint8),
}

def belief_to_rgb(belief):
    rgb = np.zeros((*belief.shape, 3), dtype=np.uint8)
    for val, color in _CMAP.items():
        rgb[belief == val] = color
    return rgb


def world_to_px(world_pos):
    """Convert world coordinates (meters) to pixel coordinates."""
    return world_pos / CELL_SIZE


def render_frame(env, step, override_positions=None):
    """Render one GIF frame.  override_positions maps agent → (cx, cy) cell array."""
    positions = override_positions if override_positions is not None else env.positions

    n   = len(env.possible_agents)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6))
    if n == 1:
        axes = [axes]

    for idx, agent in enumerate(env.possible_agents):
        ax  = axes[idx]
        rgb = belief_to_rgb(env.beliefs[agent])
        ax.imshow(rgb, origin="upper")

        # ── draw graph ────────────────────────────────────────────────
        nm = env.node_managers[agent]
        nodes = list(nm.nodes_dict)

        if nodes:
            for entry in nodes:
                node = entry.data
                px, py = world_to_px(node.coords)
                for nbr in node.neighbor_list[1:]:   # skip self (first entry)
                    nx, ny = world_to_px(np.array(nbr))
                    ax.plot([px, nx], [py, ny],
                            color="#aaaaaa", linewidth=0.5, alpha=0.6, zorder=1)

            for entry in nodes:
                node  = entry.data
                px, py = world_to_px(node.coords)
                color = "#2ecc71" if node.utility > 0 else "#95a5a6"
                size  = 6 if node.utility > 0 else 3
                ax.plot(px, py, "o", color=color,
                        markersize=size, zorder=2)

        # ── draw robots ───────────────────────────────────────────────
        for j, other in enumerate(env.possible_agents):
            x, y   = positions[other]
            color  = AGENT_COLORS[j % len(AGENT_COLORS)]
            marker = "o" if other == agent else "x"
            ms     = 12 if other == agent else 9
            ax.plot(x, y, marker, color=color,
                    markersize=ms, markeredgewidth=2,
                    markeredgecolor="white", zorder=3)

        rate  = env._explored_rate(agent) * 100
        n_nodes = sum(1 for _ in nm.nodes_dict)
        ax.set_title(
            f"{agent}  —  step {step}\n"
            f"explored {rate:.1f}%   nodes {n_nodes}",
            fontsize=10,
        )
        ax.axis("off")

    patches = [
        mpatches.Patch(color=AGENT_COLORS[i % len(AGENT_COLORS)],
                       label=env.possible_agents[i])
        for i in range(n)
    ]
    axes[-1].legend(handles=patches, loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.canvas.draw()
    w, h  = fig.canvas.get_width_height()
    buf   = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8).reshape(h, w, 4)
    frame = buf[:, :, 1:]
    plt.close(fig)
    return frame


def progress_bar(step, total, rates, bar_width=30):
    frac  = step / total
    filled = int(bar_width * frac)
    bar   = "█" * filled + "░" * (bar_width - filled)
    rate_str = "  ".join(f"{a}: {r:.1f}%" for a, r in rates.items())
    print(f"\r[{bar}] {step:>4}/{total}   {rate_str}   ", end="", flush=True)


# ── run ───────────────────────────────────────────────────────────────
env = TOMEnv(map_dir="maps", max_episode_step=N_STEPS)
obs, _ = env.reset(seed=42, episode_index=EPISODE_INDEX)

frames = [render_frame(env, step=0)]
rates  = {a: env._explored_rate(a) * 100 for a in env.possible_agents}
progress_bar(0, N_STEPS, rates)

for step in range(1, N_STEPS + 1):
    actions = {a: env.action_space(a).sample() for a in env.agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)

    rates = {a: infos[a]["explored_rate"] * 100
             for a in env.possible_agents if a in infos}
    progress_bar(step, N_STEPS, rates)

    if step % RENDER_EVERY == 0 or step == N_STEPS:
        # Render each sim sub-step for smooth motion (MARVEL style)
        n_sim = max((len(p) for p in env._sim_paths.values()), default=1)
        for s in range(n_sim):
            sim_pos = {}
            for a in env.possible_agents:
                path = env._sim_paths.get(a, [])
                sim_pos[a] = np.array(path[s]) if s < len(path) else env.positions[a]
            frames.append(render_frame(env, step=step, override_positions=sim_pos))

    if not env.agents:
        break

print()   # newline after progress bar

gif_path = os.path.join(OUT_DIR, f"episode_{EPISODE_INDEX}.gif")
imageio.mimwrite(gif_path, frames, fps=GIF_FPS)
print(f"GIF salvata → {gif_path}  ({len(frames)} frames)")
