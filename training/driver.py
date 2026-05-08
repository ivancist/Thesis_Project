"""
MAPPO training driver — MAPPOConfig and MAPPODriver.

Architecture choices
--------------------
shared_weights=True  : one Actor for all agents (homogeneous team, fewer params)
shared_weights=False : independent Actor per agent (heterogeneous specialisation)
Critic               : always single centralised network (CTDE)

MAPPO paper recommendations implemented
----------------------------------------
1. Value normalisation  — ValueNormalizer (Welford online mean/std on returns)
2. Global Critic        — sees all agents' curr_emb concatenated
3. No mini-batch split  — n_minibatches=1 by default (full batch per epoch)
4. clip_eps ≤ 0.2       — prevents large policy updates destabilising training
5. Large rollout batch  — batch = n_envs × rollout_len = 8 × 128 = 1024

Training loop (one iteration)
------------------------------
1. _collect_rollout()
   - T steps × N envs in parallel (Python synchronous, not threaded)
   - Actor forward per agent → sample action
   - Critic forward (all agents) → value estimate
   - env.step() → reward, done, next obs
   - Buffer.add() each step

2. _ppo_update()
   - Bootstrap V(s_T) with current Critic
   - compute_gae() → advantages, returns
   - K_EPOCHS × n_minibatches:
       a. Re-roll Actor GRU with TBPTT (chunk=tbptt_steps=16)
          PPO-clip loss + entropy bonus, backward per chunk
       b. Re-roll Critic GRU with TBPTT
          MSE(V_pred, normalised_returns) loss, backward per chunk

Truncated BPTT rationale
------------------------
The GRU has state across T=128 steps.  Full BPTT would require T levels of
computation graph, consuming O(T·B·H²) memory.  TBPTT truncates backprop at
every ``tbptt_steps=16`` steps, detaching the hidden state at each boundary.
The hidden state still carries forward (no reset), so temporal credit
assignment is local but context propagates globally.
"""
from __future__ import annotations

import math
import os
import time
import torch
import torch.nn as nn
import numpy as np
from torch.optim import Adam
from torch_geometric.data import Batch
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
    _HAS_TB = True
except ImportError:
    _HAS_TB = False

from parameter import N_AGENTS, MAX_EPISODE_STEP
from model.model import Actor, Critic, HIDDEN_DIM
from training.buffer import RolloutBuffer
from training.value_normalizer import ValueNormalizer
from utils.env_worker import SubprocEnv

# ── training hyper-parameters (changeable here or via MAPPOConfig) ───────────
ROLLOUT_LEN   = 128
N_ENVS        = 4
K_EPOCHS      = 4
N_MINIBATCHES = 1        # MAPPO rec 3: no mini-batches
LR_ACTOR      = 3e-4
LR_CRITIC     = 1e-4     # lowered from 3e-4 to stabilise critic (matches MARVEL scale better)
GAMMA         = 0.99
GAE_LAMBDA    = 0.95
CLIP_EPS      = 0.2      # MAPPO rec 4: ≤ 0.2
ENTROPY_COEF  = 0.05     # raised from 0.01: prevents premature entropy collapse on K_SIZE=8 action space
VALUE_COEF    = 0.5
MAX_GRAD_NORM = 0.5
TOTAL_STEPS   = 10_000_000


class MAPPOConfig:
    """Container for all MAPPO hyper-parameters."""

    def __init__(
        self,
        shared_weights:  bool  = True,
        n_envs:          int   = N_ENVS,
        rollout_len:     int   = ROLLOUT_LEN,
        k_epochs:        int   = K_EPOCHS,
        n_minibatches:   int   = N_MINIBATCHES,
        lr_actor:        float = LR_ACTOR,
        lr_critic:       float = LR_CRITIC,
        gamma:           float = GAMMA,
        gae_lambda:      float = GAE_LAMBDA,
        clip_eps:        float = CLIP_EPS,
        entropy_coef:    float = ENTROPY_COEF,   # initial α value
        entropy_target:  float = 0.5,            # target for α auto-tuning
        value_coef:      float = VALUE_COEF,
        max_grad_norm:   float = MAX_GRAD_NORM,
        total_steps:     int   = TOTAL_STEPS,
        map_dir:              str   = "maps",
        use_communication:    bool  = True,
        save_dir:        str   = "checkpoints",
        log_interval:    int   = 10,
        save_interval:   int   = 100,
        log_dir:         str   = "runs",
        tbptt_steps:     int   = 16,
        use_amp:         bool  = True,
        device:          str   = "cpu",
    ):
        self.shared_weights  = shared_weights
        self.n_envs          = n_envs
        self.rollout_len     = rollout_len
        self.k_epochs        = k_epochs
        self.n_minibatches   = n_minibatches
        self.lr_actor        = lr_actor
        self.lr_critic       = lr_critic
        self.gamma           = gamma
        self.gae_lambda      = gae_lambda
        self.clip_eps        = clip_eps
        self.entropy_coef    = entropy_coef
        self.entropy_target  = entropy_target
        self.value_coef      = value_coef
        self.max_grad_norm   = max_grad_norm
        self.total_steps     = total_steps
        self.map_dir              = map_dir
        self.use_communication    = use_communication
        self.save_dir        = save_dir
        self.log_dir         = log_dir
        self.log_interval    = log_interval
        self.save_interval   = save_interval
        self.tbptt_steps     = tbptt_steps
        self.use_amp         = use_amp and torch.device(device).type == "cuda"
        self.device          = torch.device(device)


class MAPPODriver:
    """
    Orchestrates the full MAPPO training loop.

    Manages N parallel TOMEnv instances, maintains GRU hidden states,
    fills a RolloutBuffer, and triggers PPO updates with value normalisation.
    """

    def __init__(self, cfg: MAPPOConfig):
        self.cfg    = cfg
        self.device = cfg.device
        os.makedirs(cfg.save_dir, exist_ok=True)

        # ── networks ──────────────────────────────────────────────────────
        if cfg.shared_weights:
            self._shared_actor = Actor().to(self.device)
            self.actors: list[Actor] = [self._shared_actor] * N_AGENTS
            actor_params = self._shared_actor.parameters()
        else:
            self._shared_actor = None
            self.actors = [Actor().to(self.device) for _ in range(N_AGENTS)]
            actor_params = (p for a in self.actors for p in a.parameters())

        self.critic = Critic().to(self.device)

        # ── value normalizer (MAPPO rec 1) ────────────────────────────────
        self.value_norm = ValueNormalizer()

        # ── optimizers ────────────────────────────────────────────────────
        self.actor_opt  = Adam(actor_params,              lr=cfg.lr_actor)
        self.critic_opt = Adam(self.critic.parameters(),  lr=cfg.lr_critic)

        # ── entropy auto-tuning (SAC-style α) ─────────────────────────────
        # log_alpha is a learnable scalar.  alpha = exp(log_alpha) replaces the
        # fixed entropy_coef in the actor loss.  The alpha_loss drives alpha up
        # when policy entropy < entropy_target (forces more exploration) and
        # down when entropy > target (allows exploitation).
        self.log_alpha = torch.tensor(
            math.log(max(cfg.entropy_coef, 1e-8)),
            dtype=torch.float32, device=self.device,
        ).requires_grad_(True)
        self.alpha_opt = Adam([self.log_alpha], lr=3e-4)

        # ── AMP scaler ────────────────────────────────────────────────────
        self.scaler = torch.amp.GradScaler("cuda", enabled=cfg.use_amp)

        # ── parallel environments (each in its own subprocess) ────────────
        self.workers: list[SubprocEnv] = [
            SubprocEnv(map_dir=cfg.map_dir,
                       use_communication=cfg.use_communication)
            for _ in range(cfg.n_envs)
        ]
        # Agent names are static — cache once so workers are not queried
        self._agents: list[str] = [f"robot_{i}" for i in range(N_AGENTS)]

        # ── rollout buffer ────────────────────────────────────────────────
        self.buffer = RolloutBuffer(
            rollout_len=cfg.rollout_len,
            n_envs=cfg.n_envs,
        )

        # ── runtime state ─────────────────────────────────────────────────
        self._actor_hiddens: list[torch.Tensor | None] = [None] * N_AGENTS
        self._critic_hidden: torch.Tensor | None       = None
        self._obs: list[list] | None = None   # [n_envs][n_agents] of PyG Data

        self.total_steps   = 0
        self.total_updates = 0

        # ── TensorBoard ───────────────────────────────────────────────────
        if _HAS_TB:
            self.writer = SummaryWriter(log_dir=cfg.log_dir)
        else:
            self.writer = None
            print("tensorboard not found — stdout logging only.")

    # ------------------------------------------------------------------
    # Env management
    # ------------------------------------------------------------------
    def _reset_all(self) -> None:
        self._actor_hiddens = [None] * N_AGENTS
        self._critic_hidden = None
        # Send all resets in parallel, then collect — O(max latency) not O(sum)
        for worker in self.workers:
            worker.send_reset(episode_index=np.random.randint(0, 10000))
        self._obs = []
        for worker in self.workers:
            obs_dict, _ = worker.recv()
            self._obs.append([obs_dict[ag] for ag in self._agents])

    def _reset_env(self, env_idx: int) -> None:
        obs_dict, _ = self.workers[env_idx].reset(
            episode_index=np.random.randint(0, 10000)
        )
        self._obs[env_idx] = [obs_dict[ag] for ag in self._agents]
        for a in range(N_AGENTS):
            if self._actor_hiddens[a] is not None:
                self._actor_hiddens[a][env_idx].zero_()
        if self._critic_hidden is not None:
            self._critic_hidden[env_idx].zero_()

    # ------------------------------------------------------------------
    # Rollout collection
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _collect_rollout(self) -> tuple[float, float]:
        """Collect cfg.rollout_len steps. Returns (mean_return, mean_explored)."""
        self.buffer.reset(self._actor_hiddens, self._critic_hidden)

        episode_returns:  list[float] = []
        episode_explored: list[float] = []
        env_returns = [0.0] * self.cfg.n_envs

        for _ in range(self.cfg.rollout_len):
            N = self.cfg.n_envs

            actions_np  = np.zeros((N, N_AGENTS), dtype=int)
            log_probs_t = torch.zeros(N, N_AGENTS)
            rewards_t   = torch.zeros(N, N_AGENTS)

            # ── actor forward: one batch per agent over all envs ──────────
            for a, actor in enumerate(self.actors):
                batch = _make_pyg_batch([self._obs[n][a] for n in range(N)], self.device)
                logits, new_h = actor(batch, self._actor_hiddens[a])
                dist = torch.distributions.Categorical(logits=logits)
                sampled = dist.sample()
                log_probs_t[:, a] = dist.log_prob(sampled)
                actions_np[:, a]  = sampled.cpu().numpy()
                self._actor_hiddens[a] = new_h

            # ── critic forward ────────────────────────────────────────────
            critic_batches = [
                _make_pyg_batch([self._obs[n][a] for n in range(N)], self.device)
                for a in range(N_AGENTS)
            ]
            values_norm_t, self._critic_hidden = self.critic(
                critic_batches, self._critic_hidden
            )
            values_norm_t = values_norm_t.squeeze(-1)               # (N,)
            # Denormalize for GAE and buffer storage (real-scale values)
            values_t = self.value_norm.denormalize(values_norm_t).cpu()

            # ── snapshot s_t BEFORE stepping ──────────────────────────────
            # CRITICAL: the buffer must store the observation that PRODUCED the
            # action (s_t), NOT the next observation (s_{t+1}). PyG Data objects
            # are kept alive by these references even after self._obs is rebound
            # to s_{t+1} below, since list reassignment (self._obs[n] = ...)
            # only changes the outer list slot, not the existing Data objects.
            graph_data_list = [
                [self._obs[n][a] for n in range(N)]
                for a in range(N_AGENTS)
            ]

            # ── step all envs in parallel ─────────────────────────────────
            # Phase 1: send actions to every worker simultaneously so their
            # env.step() calls (Dijkstra / A* / sensor_work) overlap.
            for n, worker in enumerate(self.workers):
                act_dict = {
                    self._agents[a]: int(actions_np[n, a])
                    for a in range(N_AGENTS)
                }
                worker.send_step(act_dict)

            # Phase 2: collect results (workers computed in parallel above)
            dones_t = torch.zeros(N)
            for n, worker in enumerate(self.workers):
                obs_dict, rew_dict, term_dict, trunc_dict, info_dict = worker.recv()

                for a, ag in enumerate(self._agents):
                    r = rew_dict.get(ag, 0.0)
                    rewards_t[n, a]  = r
                    env_returns[n]  += r

                done = any(trunc_dict.values()) or any(term_dict.values())
                dones_t[n] = float(done)
                if done:
                    episode_returns.append(env_returns[n])
                    episode_explored.append(float(np.mean(
                        [info_dict[ag]["explored_rate"] for ag in self._agents]
                    )))
                    env_returns[n] = 0.0
                    self._reset_env(n)
                else:
                    self._obs[n] = [obs_dict[ag] for ag in self._agents]

            # ── store step in buffer ──────────────────────────────────────
            # graph_data_list was captured ABOVE before self._obs was updated,
            # so it correctly contains s_t (the obs that produced actions_np[t]).
            self.buffer.add(
                graph_data_list,
                torch.from_numpy(actions_np),
                log_probs_t.cpu(),
                rewards_t.cpu(),
                dones_t.cpu(),
                values_t,
            )
            self.total_steps += N

        mean_ret      = float(np.mean(episode_returns))  if episode_returns  else 0.0
        mean_explored = float(np.mean(episode_explored)) if episode_explored else 0.0
        return mean_ret, mean_explored

    # ------------------------------------------------------------------
    # PPO update
    # ------------------------------------------------------------------
    def _ppo_update(self) -> dict[str, float]:
        """Run K_EPOCHS PPO updates. Returns loss stats."""
        cfg = self.cfg

        # Bootstrap value for the step after the rollout
        with torch.no_grad():
            critic_batches = [
                _make_pyg_batch([self._obs[n][a] for n in range(cfg.n_envs)], self.device)
                for a in range(N_AGENTS)
            ]
            last_val_norm, _ = self.critic(critic_batches, self._critic_hidden)
            last_val = self.value_norm.denormalize(
                last_val_norm.squeeze(-1)
            ).cpu()                                             # (N,) real scale

        self.buffer.compute_gae(last_val, gamma=cfg.gamma, lam=cfg.gae_lambda)

        stats     = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}
        n_updates = 0
        chunk     = cfg.tbptt_steps
        amp_ctx   = lambda: torch.autocast("cuda", enabled=cfg.use_amp)  # noqa: E731

        for _ in range(cfg.k_epochs):
            for batch in self.buffer.batches(cfg.n_minibatches):
                T_b = cfg.rollout_len
                b   = batch["actions"].shape[1]

                adv   = batch["advantages"].to(self.device)      # (T, b)
                ret   = batch["returns"].to(self.device)          # (T, b)
                acts  = batch["actions"].to(self.device)          # (T, b, A)
                lpold = batch["log_probs_old"].to(self.device)    # (T, b, A)

                # Normalise value targets (MAPPO rec 1)
                norm_ret = self.value_norm.normalize(ret.cpu()).to(self.device)

                # ── re-roll actors with truncated BPTT ────────────────────
                new_log_probs = torch.zeros(T_b, b, N_AGENTS, device=self.device)
                entropy_accum = torch.zeros(1, device=self.device)

                actor_hiddens = [
                    batch["actor_hiddens"][a].to(self.device)
                    if batch["actor_hiddens"][a] is not None else None
                    for a in range(N_AGENTS)
                ]

                self.actor_opt.zero_grad()
                for c_start in range(0, T_b, chunk):
                    c_end   = min(c_start + chunk, T_b)
                    h_chunk = [
                        h.detach() if h is not None else None
                        for h in actor_hiddens
                    ]

                    chunk_lp  = torch.zeros(c_end - c_start, b, N_AGENTS, device=self.device)
                    chunk_ent = torch.zeros(1, device=self.device)

                    for a, actor in enumerate(self.actors):
                        h = h_chunk[a]
                        for t in range(c_start, c_end):
                            pyg_b = _make_pyg_batch(
                                batch["graph_data"][a][t], self.device
                            )
                            with amp_ctx():
                                logits, h = actor(pyg_b, h)
                            dist = torch.distributions.Categorical(logits=logits)
                            chunk_lp[t - c_start, :, a] = dist.log_prob(acts[t, :, a])
                            chunk_ent += dist.entropy().mean()
                        actor_hiddens[a] = h

                    lpo_chunk = lpold[c_start:c_end]
                    adv_chunk = adv[c_start:c_end].unsqueeze(-1)
                    ratio     = torch.exp(chunk_lp - lpo_chunk)
                    surr1     = ratio * adv_chunk
                    surr2     = ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv_chunk
                    chunk_actor_loss = (
                        -torch.min(surr1, surr2).mean()
                        - self.log_alpha.exp().detach() * chunk_ent / ((c_end - c_start) * b * N_AGENTS)
                    )
                    self.scaler.scale(
                        chunk_actor_loss * (c_end - c_start) / T_b
                    ).backward()

                    new_log_probs[c_start:c_end] = chunk_lp.detach()
                    entropy_accum += chunk_ent.detach()

                self.scaler.unscale_(self.actor_opt)
                nn.utils.clip_grad_norm_(self._get_actor_params(), cfg.max_grad_norm)
                self.scaler.step(self.actor_opt)
                self.scaler.update()

                with torch.no_grad():
                    ratio_full = torch.exp(new_log_probs - lpold)
                    adv_full   = adv.unsqueeze(-1).expand_as(ratio_full)
                    s1 = ratio_full * adv_full
                    s2 = ratio_full.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv_full
                    actor_loss_log = -torch.min(s1, s2).mean()

                # ── re-roll critic with truncated BPTT ────────────────────
                h_c = batch["critic_hidden"]
                if h_c is not None:
                    h_c = h_c.to(self.device)

                values_pred = torch.zeros(T_b, b, device=self.device)

                self.critic_opt.zero_grad()
                for c_start in range(0, T_b, chunk):
                    c_end    = min(c_start + chunk, T_b)
                    h_c      = h_c.detach() if h_c is not None else None
                    vp_chunk = torch.zeros(c_end - c_start, b, device=self.device)

                    for t in range(c_start, c_end):
                        critic_batches_t = [
                            _make_pyg_batch(batch["graph_data"][a][t], self.device)
                            for a in range(N_AGENTS)
                        ]
                        with amp_ctx():
                            v_t, h_c = self.critic(critic_batches_t, h_c)
                        vp_chunk[t - c_start] = v_t.squeeze(-1)

                    chunk_critic_loss = cfg.value_coef * nn.functional.mse_loss(
                        vp_chunk, norm_ret[c_start:c_end]
                    )
                    self.scaler.scale(
                        chunk_critic_loss * (c_end - c_start) / T_b
                    ).backward()
                    values_pred[c_start:c_end] = vp_chunk.detach()

                self.scaler.unscale_(self.critic_opt)
                nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
                self.scaler.step(self.critic_opt)
                self.scaler.update()

                with torch.no_grad():
                    critic_loss_log = cfg.value_coef * nn.functional.mse_loss(
                        values_pred, norm_ret
                    )

                stats["actor_loss"]  += actor_loss_log.item()
                stats["critic_loss"] += critic_loss_log.item()
                stats["entropy"]     += (
                    entropy_accum / (T_b * b * N_AGENTS)
                ).item()
                n_updates += 1

        for k in stats:
            stats[k] /= n_updates

        # ── α update: steer entropy toward entropy_target ─────────────────
        # alpha_loss > 0 when entropy < target → log_alpha increases → larger
        # entropy bonus next update → policy is pushed to explore more.
        mean_entropy = stats["entropy"]
        alpha_loss   = self.log_alpha * (mean_entropy - cfg.entropy_target)
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        stats["alpha"] = self.log_alpha.exp().item()

        return stats

    def _get_actor_params(self):
        if self.cfg.shared_weights:
            return self._shared_actor.parameters()
        return (p for a in self.actors for p in a.parameters())

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    def _log_table(self, update, total_updates, elapsed, explored, ret, stats):
        sps = self.total_steps / max(elapsed, 1e-6)
        W   = 65
        sep = "─" * W
        tqdm.write(
            f"\n{sep}\n"
            f" Update {update:>6,} / {total_updates:<6,}   "
            f"Steps {self.total_steps:>10,} / {self.cfg.total_steps:,}   "
            f"{sps:>6,.0f} sps\n"
            f"{sep}\n"
            f"  {'Explored':>10}  {'Return':>8}  "
            f"{'A.Loss':>8}  {'C.Loss':>8}  {'Entropy':>8}\n"
            f"  {explored*100:>9.1f}%  {ret:>8.3f}  "
            f"{stats['actor_loss']:>8.4f}  "
            f"{stats['critic_loss']:>8.4f}  "
            f"{stats['entropy']:>8.4f}\n"
            f"{sep}"
        )

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------
    def train(self) -> None:
        cfg           = self.cfg
        total_updates = cfg.total_steps // (cfg.rollout_len * cfg.n_envs)
        milestones    = {int(cfg.total_steps * p / 100): p for p in (25, 50, 75, 100)}
        self._reset_all()

        tqdm.write(
            f"Training  shared_weights={cfg.shared_weights}  "
            f"n_envs={cfg.n_envs}  rollout_len={cfg.rollout_len}  "
            f"device={cfg.device}  amp={cfg.use_amp}\n"
            f"Total steps: {cfg.total_steps:,}  |  "
            f"Updates: {total_updates:,}  |  "
            f"TensorBoard: {cfg.log_dir}"
        )

        t0  = time.time()
        bar = tqdm(
            total=cfg.total_steps, unit="step",
            dynamic_ncols=True, desc="training",
        )
        bar.update(self.total_steps)

        while self.total_steps < cfg.total_steps:
            prev_steps              = self.total_steps
            mean_ret, mean_explored = self._collect_rollout()
            stats                   = self._ppo_update()
            self.total_updates     += 1
            bar.update(self.total_steps - prev_steps)

            for threshold, pct in milestones.items():
                if prev_steps < threshold <= self.total_steps:
                    path = os.path.join(cfg.save_dir, f"ckpt_{pct:03d}.pt")
                    tqdm.write(f"\n  ▶ Milestone {pct}% — saving {path}")
                    self.save(path)

            if self.total_updates % cfg.save_interval == 0:
                path = os.path.join(cfg.save_dir, f"step_{self.total_steps}.pt")
                self.save(path)

            if self.total_updates % cfg.log_interval == 0:
                elapsed = time.time() - t0
                self._log_table(
                    self.total_updates, total_updates,
                    elapsed, mean_explored, mean_ret, stats,
                )
                if self.writer is not None:
                    s = self.total_steps
                    self.writer.add_scalar("train/explored_rate",  mean_explored,        s)
                    self.writer.add_scalar("train/episode_return", mean_ret,             s)
                    self.writer.add_scalar("train/actor_loss",     stats["actor_loss"],  s)
                    self.writer.add_scalar("train/critic_loss",    stats["critic_loss"], s)
                    self.writer.add_scalar("train/entropy",        stats["entropy"],     s)
                    self.writer.add_scalar(
                        "train/steps_per_sec",
                        self.total_steps / max(time.time() - t0, 1e-6), s,
                    )

        bar.close()
        if self.writer is not None:
            self.writer.close()
        self.close()
        tqdm.write("Training complete.")

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        state = {
            "total_steps":    self.total_steps,
            "total_updates":  self.total_updates,
            "critic":         self.critic.state_dict(),
            "critic_opt":     self.critic_opt.state_dict(),
            "actor_opt":      self.actor_opt.state_dict(),
            "shared_weights": self.cfg.shared_weights,
            "value_norm_mean": self.value_norm.mean,
            "value_norm_var":  self.value_norm.var,
            "value_norm_count": self.value_norm.count,
        }
        if self.cfg.shared_weights:
            state["actor"] = self._shared_actor.state_dict()
        else:
            for i, actor in enumerate(self.actors):
                state[f"actor_{i}"] = actor.state_dict()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(state, path)
        tqdm.write(f"  Saved → {path}")

    def close(self) -> None:
        for worker in self.workers:
            worker.close()

    def load(self, path: str) -> None:
        state = torch.load(path, map_location=self.device)
        self.critic.load_state_dict(state["critic"])
        self.critic_opt.load_state_dict(state["critic_opt"])
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.total_steps   = state["total_steps"]
        self.total_updates = state["total_updates"]
        if "value_norm_mean" in state:
            self.value_norm.mean  = state["value_norm_mean"]
            self.value_norm.var   = state["value_norm_var"]
            self.value_norm.count = state["value_norm_count"]
        if state["shared_weights"]:
            self._shared_actor.load_state_dict(state["actor"])
        else:
            for i, actor in enumerate(self.actors):
                actor.load_state_dict(state[f"actor_{i}"])
        tqdm.write(f"  Loaded ← {path}  (step {self.total_steps:,})")


# ─────────────────────────────────────────────────────────────────────────────
# PyG batching helper
# ─────────────────────────────────────────────────────────────────────────────

def _make_pyg_batch(
    data_list: list,
    device: torch.device,
) -> Batch:
    """Batch a list of PyG Data objects and move to device."""
    return Batch.from_data_list(data_list).to(device)