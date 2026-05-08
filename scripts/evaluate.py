"""
Evaluate trained MAPPO agents.

Two modes
---------
Run mode (default)
    Loads the four milestone checkpoints (25 / 50 / 75 / 100 %) produced by
    train.py for a given run, runs one episode per checkpoint on the **same**
    randomly chosen map, and prints a comparison table so you can see how
    behaviour improves with training.  GIFs are saved to docs/ by default
    (eval_ckpt_025.gif … eval_ckpt_100.gif) so they can be committed and
    referenced in README.md.

    python scripts/evaluate.py                          # latest run, with GIFs
    python scripts/evaluate.py --run shared_n8_T128    # specific run, with GIFs
    python scripts/evaluate.py --no-gif                # skip GIF generation
    python scripts/evaluate.py --greedy                # argmax policy
    python scripts/evaluate.py --device cuda           # run on GPU
    python scripts/evaluate.py --seed 42               # fix random seed
    python scripts/evaluate.py --gif-fps 10            # slower GIFs

Single-checkpoint mode
    Evaluates one checkpoint over N episodes.  Pass --gif to save GIFs.

    python scripts/evaluate.py --checkpoint checkpoints/shared_n8_T128/ckpt_100.pt
    python scripts/evaluate.py --checkpoint checkpoints/shared_n8_T128/ckpt_100.pt \\
        --n-episodes 10 --greedy --gif --gif-dir gifs_eval --device cuda

Common options
    --map-dir PATH        map directory (default: maps)
    --checkpoints-root P  parent dir of run sub-dirs (default: checkpoints)
    --device DEVICE       cpu / cuda (default: cpu)
    --greedy              argmax policy instead of stochastic sampling
    --gif-fps N           GIF frame rate in fps (default: 15)
    --seed N              random seed (default: 0)

Run-mode options
    --run RUN_NAME        run name under checkpoints/ (default: latest run)
    --no-gif              disable GIF generation (GIFs are on by default)
    --gif-dir PATH        GIF output directory (default: docs)

Single-checkpoint options
    --checkpoint PATH     path to a .pt checkpoint file
    --n-episodes N        number of episodes to run (default: 5)
    --gif                 save a GIF for each episode (off by default)
    --gif-dir PATH        GIF output directory (default: gifs_eval)
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import imageio.v2 as imageio
from PIL import Image, ImageDraw
from skimage.draw import line as _skline, disk as _skdisk

from utils.env import TOMEnv
from model.model import Actor
from parameter import FREE, OCCUPIED, UNKNOWN, N_AGENTS, CELL_SIZE

AGENT_COLORS = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]

# Milestone percentages produced by the training driver
_MILESTONE_PCTS = [25, 50, 75, 100]


# ─────────────────────────────────────────────────────────────────────────────
# Rendering
# ─────────────────────────────────────────────────────────────────────────────

_CMAP = {
    FREE:     np.array([245, 245, 245], dtype=np.uint8),
    OCCUPIED: np.array([ 40,  40,  40], dtype=np.uint8),
    UNKNOWN:  np.array([160, 160, 160], dtype=np.uint8),
}

_PANEL_SCALE = 3   # upscale factor: one map cell → _PANEL_SCALE pixels


def _belief_to_rgb(belief: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*belief.shape, 3), dtype=np.uint8)
    for val, color in _CMAP.items():
        rgb[belief == val] = color
    return rgb


def _hex_to_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _render_frame(env: TOMEnv, step: int, override_positions=None) -> np.ndarray:
    """
    Render one frame as an RGB numpy array using skimage.draw (no matplotlib).

    ~50-100× faster than the matplotlib version: no figure objects are created
    or destroyed — all drawing is direct numpy array manipulation.
    """
    positions = override_positions if override_positions is not None else env.positions
    S         = _PANEL_SCALE
    panels    = []

    for agent in env.possible_agents:
        belief = env.beliefs[agent]
        H, W   = belief.shape
        # Nearest-neighbour upsample
        img    = _belief_to_rgb(belief).repeat(S, axis=0).repeat(S, axis=1).copy()
        pH, pW = H * S, W * S

        nm = env.node_managers[agent]

        # ── edges (gray lines) ────────────────────────────────────────────
        for entry in list(nm.nodes_dict):
            nd = entry.data
            r0 = int(nd.coords[1] / CELL_SIZE * S)
            c0 = int(nd.coords[0] / CELL_SIZE * S)
            for nbr in nd.neighbor_list[1:]:
                r1 = int(nbr[1] / CELL_SIZE * S)
                c1 = int(nbr[0] / CELL_SIZE * S)
                rr, cc = _skline(
                    max(0, min(r0, pH - 1)), max(0, min(c0, pW - 1)),
                    max(0, min(r1, pH - 1)), max(0, min(c1, pW - 1)),
                )
                img[rr, cc] = (170, 170, 170)

        # ── nodes (filled circles) ────────────────────────────────────────
        for entry in list(nm.nodes_dict):
            nd     = entry.data
            r      = int(nd.coords[1] / CELL_SIZE * S)
            c      = int(nd.coords[0] / CELL_SIZE * S)
            radius = 2 * S if nd.utility > 0 else S
            color  = (46, 204, 113) if nd.utility > 0 else (149, 165, 166)
            rr, cc = _skdisk((r, c), radius, shape=(pH, pW))
            img[rr, cc] = color

        # ── agents (white ring + colour fill) ────────────────────────────
        for j, other in enumerate(env.possible_agents):
            x, y   = int(positions[other][0]), int(positions[other][1])
            r, c   = y * S, x * S
            radius = 3 * S if other == agent else 2 * S
            color  = _hex_to_rgb(AGENT_COLORS[j % len(AGENT_COLORS)])
            rr, cc = _skdisk((r, c), radius + S, shape=(pH, pW))
            img[rr, cc] = (255, 255, 255)
            rr, cc = _skdisk((r, c), radius, shape=(pH, pW))
            img[rr, cc] = color

        panels.append(img)

    frame = np.concatenate(panels, axis=1)

    # ── text labels (PIL, one per panel) ─────────────────────────────────
    pil  = Image.fromarray(frame)
    draw = ImageDraw.Draw(pil)
    n    = len(env.possible_agents)
    pH   = frame.shape[0]
    pW_panel = frame.shape[1] // n
    for idx, agent in enumerate(env.possible_agents):
        rate    = env._explored_rate(agent) * 100
        n_nodes = sum(1 for _ in env.node_managers[agent].nodes_dict)
        text    = f"{agent}  step {step}  {rate:.1f}%  {n_nodes} nodes"
        x_off   = idx * pW_panel + 6
        # shadow then text for readability on any background
        draw.text((x_off + 1, 6), text, fill=(255, 255, 255))
        draw.text((x_off,     5), text, fill=(30,  30,  30))
    # agent colour legend at bottom-right of last panel
    for j, other in enumerate(env.possible_agents):
        color = _hex_to_rgb(AGENT_COLORS[j % len(AGENT_COLORS)])
        y_leg = pH - 16 - j * 14
        draw.rectangle([(frame.shape[1] - 80, y_leg),
                        (frame.shape[1] - 66, y_leg + 10)], fill=color)
        draw.text((frame.shape[1] - 62, y_leg), other, fill=(30, 30, 30))

    return np.array(pil)


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint utilities
# ─────────────────────────────────────────────────────────────────────────────

def load_actors(path: str, device: torch.device) -> list[Actor]:
    """
    Reconstruct Actor(s) from a checkpoint saved by MAPPODriver.
    Handles both shared-weights and separate-weights formats.
    """
    state  = torch.load(path, map_location=device)
    shared = state.get("shared_weights", True)
    if shared:
        actor = Actor().to(device)
        actor.load_state_dict(state["actor"])
        actor.eval()
        return [actor] * N_AGENTS
    else:
        actors = []
        for i in range(N_AGENTS):
            a = Actor().to(device)
            a.load_state_dict(state[f"actor_{i}"])
            a.eval()
            actors.append(a)
        return actors


def find_run_dir(run_name: str | None, checkpoints_root: str = "checkpoints") -> str:
    """
    Return the checkpoint directory for *run_name*.
    If *run_name* is None, return the most-recently modified subdirectory.
    """
    if run_name is not None:
        path = os.path.join(checkpoints_root, run_name)
        if not os.path.isdir(path):
            raise FileNotFoundError(f"Run directory not found: {path}")
        return path

    subdirs = [
        os.path.join(checkpoints_root, d)
        for d in os.listdir(checkpoints_root)
        if os.path.isdir(os.path.join(checkpoints_root, d))
    ]
    if not subdirs:
        raise FileNotFoundError(f"No run directories found under {checkpoints_root}/")
    return max(subdirs, key=os.path.getmtime)


def find_milestone_checkpoints(run_dir: str) -> dict[int, str]:
    """
    Scan *run_dir* for milestone checkpoints (ckpt_025.pt … ckpt_100.pt).
    Returns a dict {pct: path} for all that exist.
    """
    found = {}
    for pct in _MILESTONE_PCTS:
        path = os.path.join(run_dir, f"ckpt_{pct:03d}.pt")
        if os.path.isfile(path):
            found[pct] = path
    return found


# ─────────────────────────────────────────────────────────────────────────────
# Episode runner
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_episode(
    env:         TOMEnv,
    actors:      list[Actor],
    device:      torch.device,
    greedy:      bool,
    save_gif:    bool,
    episode_idx: int = 0,
    label:       str = "",
) -> dict:
    """
    Run one episode and return statistics.

    Parameters
    ----------
    env         : TOMEnv instance (will be reset internally)
    actors      : list of Actor networks (one per agent, may share weights)
    device      : torch device
    greedy      : if True use argmax instead of sampling
    save_gif    : if True accumulate rendered frames
    episode_idx : which map to load on reset
    label       : short string shown in the progress bar description

    Returns
    -------
    dict with keys: steps, total_reward, explored_rate, mean_explored, frames
    """
    from model.model import obs_to_pyg_batch

    obs_dict, _ = env.reset(episode_index=episode_idx)
    agents       = env.possible_agents
    hiddens      = [None] * N_AGENTS
    frames       = [_render_frame(env, step=0)] if save_gif else []

    total_reward = {a: 0.0 for a in agents}
    step         = 0

    desc = f"  {label}" if label else "  episode"
    bar  = tqdm(total=env.max_episode_step, desc=desc,
                leave=False, unit="step", dynamic_ncols=True)

    while env.agents:
        for i, agent in enumerate(agents):
            batch              = obs_to_pyg_batch(obs_dict[agent], device)
            logits, hiddens[i] = actors[i](batch, hiddens[i])
            action             = (logits.argmax(-1) if greedy
                                  else torch.distributions.Categorical(logits=logits).sample())
            obs_dict[agent + "_action"] = action.item()   # temp store

        actions = {ag: obs_dict.pop(ag + "_action") for ag in agents}
        obs_dict, rewards, _, truncations, _ = env.step(actions)
        step += 1
        bar.update(1)

        for a in agents:
            total_reward[a] += rewards.get(a, 0.0)

        if save_gif:
            n_sim = max((len(p) for p in env._sim_paths.values()), default=1)
            for s in range(n_sim):
                sim_pos = {
                    a: np.array(env._sim_paths[a][s])
                       if s < len(env._sim_paths.get(a, []))
                       else env.positions[a]
                    for a in env.possible_agents
                }
                frames.append(_render_frame(env, step=step, override_positions=sim_pos))

        if all(truncations.values()):
            break

    bar.close()

    final_rates = {a: env._explored_rate(a) for a in agents}
    return {
        "steps":         step,
        "total_reward":  {a: round(total_reward[a], 4) for a in agents},
        "explored_rate": {a: round(final_rates[a], 4)  for a in agents},
        "mean_explored": round(float(np.mean(list(final_rates.values()))), 4),
        "frames":        frames,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation modes
# ─────────────────────────────────────────────────────────────────────────────

def eval_run(args, device: torch.device) -> None:
    """
    Run-mode evaluation: one episode per milestone checkpoint, same map.

    Loads ckpt_025 / ckpt_050 / ckpt_075 / ckpt_100 from the chosen run,
    picks one random map index, runs each checkpoint on that map, and prints
    a side-by-side comparison table.

    GIFs are generated by default and saved to docs/ so they can be committed
    and referenced in README.md.  Pass --no-gif to skip.
    """
    run_dir     = find_run_dir(args.run, args.checkpoints_root)
    milestones  = find_milestone_checkpoints(run_dir)

    if not milestones:
        print(f"No milestone checkpoints found in {run_dir}.")
        print("Train with train.py first, or use --checkpoint for single-checkpoint mode.")
        return

    save_gif = not args.no_gif
    gif_dir  = args.gif_dir   # defaults to "docs"

    # Same map for all checkpoints — pick randomly from the test set
    n_maps  = len([f for f in os.listdir(args.map_dir) if f.endswith(".png")])
    map_idx = np.random.randint(0, n_maps)

    if save_gif:
        os.makedirs(gif_dir, exist_ok=True)

    env      = TOMEnv(map_dir=args.map_dir)
    results  = {}
    map_file = None   # filled after first episode reset

    for pct in sorted(milestones):
        path   = milestones[pct]
        actors = load_actors(path, device)
        label  = f"ckpt {pct:3d}%"
        tqdm.write(f"  Loading {path}")
        result = run_episode(
            env, actors, device,
            greedy=args.greedy, save_gif=save_gif,
            episode_idx=map_idx, label=label,
        )
        if map_file is None:
            map_file = getattr(env, "current_map_file", str(map_idx))
        results[pct] = result

        if save_gif and result["frames"]:
            gif_path = os.path.join(gif_dir, f"eval_ckpt_{pct:03d}.gif")
            tqdm.write(f"  Saving GIF → {gif_path}  ({len(result['frames'])} frames) ...")
            imageio.mimwrite(gif_path, result["frames"], fps=args.gif_fps)
            tqdm.write(f"  GIF saved  → {gif_path}")

    print(f"\nRun: {run_dir}")
    print(f"Map file: {map_file}  |  Checkpoints found: {sorted(milestones)}")
    print(f"Policy: {'greedy (argmax)' if args.greedy else 'stochastic (sampling)'}")
    if save_gif:
        print(f"GIFs  : {gif_dir}/eval_ckpt_{{025..100}}.gif")

    # ── comparison table ──────────────────────────────────────────────────────
    W   = 65
    sep = "─" * W
    print(f"\n{sep}")
    print(f" Comparison  —  map {map_file}  —  {os.path.basename(run_dir)}")
    print(sep)
    print(f"  {'Checkpoint':>12}  {'Explored':>10}  {'Steps':>6}  "
          + "  ".join(f"agent{i}" for i in range(N_AGENTS)))
    print(sep)
    for pct, r in sorted(results.items()):
        agent_rates = "  ".join(
            f"{v*100:6.1f}%" for v in r["explored_rate"].values()
        )
        print(f"  {pct:>10}%   {r['mean_explored']*100:>9.1f}%  "
              f"{r['steps']:>6}   {agent_rates}")
    print(sep + "\n")


def eval_single(args, device: torch.device) -> None:
    """
    Single-checkpoint evaluation over N episodes.
    """
    print(f"\nLoading checkpoint: {args.checkpoint}")
    actors = load_actors(args.checkpoint, device)
    print(f"  {'shared weights' if actors[0] is actors[-1] else 'separate weights'}  |  "
          f"greedy={'yes' if args.greedy else 'no'}\n")

    if args.gif:
        os.makedirs(args.gif_dir, exist_ok=True)

    env          = TOMEnv(map_dir=args.map_dir)
    n_maps       = len([f for f in os.listdir(args.map_dir) if f.endswith(".png")])
    map_indices  = np.random.choice(n_maps, size=args.n_episodes, replace=False
                                    if args.n_episodes <= n_maps else True)
    all_explored = []
    all_steps    = []

    outer = tqdm(range(args.n_episodes), desc="episodes", unit="ep", dynamic_ncols=True)
    for ep in outer:
        map_idx = int(map_indices[ep])
        result = run_episode(
            env, actors, device,
            greedy=args.greedy, save_gif=args.gif,
            episode_idx=map_idx, label=f"ep {ep+1}/{args.n_episodes}",
        )
        map_file = getattr(env, "current_map_file", str(map_idx))
        all_explored.append(result["mean_explored"])
        all_steps.append(result["steps"])

        rate_str = "  ".join(
            f"{a}: {r*100:.1f}%" for a, r in result["explored_rate"].items()
        )
        tqdm.write(f"  ep {ep+1:>3}  map={map_file}  steps={result['steps']}  {rate_str}")

        if args.gif and result["frames"]:
            stem     = os.path.splitext(map_file)[0]
            gif_path = os.path.join(args.gif_dir, f"episode_{ep}_map{stem}.gif")
            tqdm.write(f"  Saving GIF → {gif_path}  ({len(result['frames'])} frames) ...")
            imageio.mimwrite(gif_path, result["frames"], fps=args.gif_fps)
            tqdm.write(f"  GIF saved  → {gif_path}")

    outer.close()

    W   = 65
    sep = "─" * W
    print(f"\n{sep}")
    print(f" Summary  —  {args.n_episodes} episodes")
    print(sep)
    print(f"  Explored  mean {np.mean(all_explored)*100:.1f}%  "
          f"± {np.std(all_explored)*100:.1f}%  "
          f"[{np.min(all_explored)*100:.1f}% – {np.max(all_explored)*100:.1f}%]")
    print(f"  Steps     mean {np.mean(all_steps):.1f}")
    print(sep + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Evaluate trained MAPPO agents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── mode ──────────────────────────────────────────────────────────────────
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--run", type=str, default=None, metavar="RUN_NAME",
        help="Run-mode: name of a run under checkpoints/ "
             "(omit to use the most recent run)",
    )
    mode.add_argument(
        "--checkpoint", type=str, default=None, metavar="PATH",
        help="Single-checkpoint mode: path to a .pt file",
    )

    # ── environment / model ───────────────────────────────────────────────────
    p.add_argument("--map-dir",          type=str, default="maps_test",
                   help="Map directory for evaluation (default: maps_test)")
    p.add_argument("--checkpoints-root", type=str, default="checkpoints",
                   help="Parent directory that contains run sub-directories")
    p.add_argument("--device",  type=str, default="cpu")
    p.add_argument("--greedy",  action="store_true",
                   help="Argmax policy instead of stochastic sampling")

    # ── GIF ───────────────────────────────────────────────────────────────────
    # Run mode:    GIFs are ON by default → disable with --no-gif
    # Single mode: GIFs are OFF by default → enable with --gif
    p.add_argument("--no-gif", action="store_true",
                   help="(run mode) disable GIF generation; GIFs are on by default")
    p.add_argument("--gif",    action="store_true",
                   help="(single-checkpoint mode) save one GIF per episode")
    p.add_argument("--gif-dir", type=str, default=None,
                   help="GIF output directory "
                        "(default: docs for run mode, gifs_eval for single mode)")
    p.add_argument("--gif-fps", type=int, default=15)

    # ── single-checkpoint only ────────────────────────────────────────────────
    p.add_argument("--n-episodes", type=int, default=5,
                   help="Episodes to run in single-checkpoint mode")

    p.add_argument("--seed", type=int, default=None,
                   help="Random seed for reproducibility (default: random)")
    args = p.parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    device = torch.device(args.device)

    if args.checkpoint is not None:
        # Single-checkpoint mode: default gif_dir is gifs_eval
        if args.gif_dir is None:
            args.gif_dir = "gifs_eval"
        eval_single(args, device)
    else:
        # Run mode: default gif_dir is docs (for README-ready GIFs)
        if args.gif_dir is None:
            args.gif_dir = "docs"
        eval_run(args, device)


if __name__ == "__main__":
    main()
