"""
Subprocess environment worker for parallel MAPPO rollout collection.

Each TOMEnv runs in its own OS process.  The driver communicates via a
multiprocessing.Pipe using a simple command protocol:

    ("reset", {kwargs})     →  (obs_dict, info_dict)
    ("step",  action_dict)  →  (obs_dict, rew_dict, term_dict, trunc_dict, info_dict)
    ("close", None)         →  worker exits

Usage pattern (send first, receive later):

    # Send all actions — workers start computing in parallel
    for worker, act in zip(workers, action_dicts):
        worker.send_step(act)

    # Collect results — heavy env.step() ran in parallel above
    for worker in workers:
        obs, rew, term, trunc, info = worker.recv()
"""
import multiprocessing as mp
import torch
import torch.multiprocessing as tmp

# PyTorch defaults to sharing tensors via file-descriptors (SCM_RIGHTS).
# In Docker that mechanism is restricted; 'file_system' uses /dev/shm instead
# and works reliably across container environments.
tmp.set_sharing_strategy("file_system")


def _worker_fn(conn, map_dir: str, env_kwargs: dict) -> None:
    """Entry point for the worker process.  Owns one TOMEnv instance."""
    # Apply sharing strategy in the child process as well (inherited via fork,
    # but set explicitly to be safe with spawn-based launchers).
    tmp.set_sharing_strategy("file_system")
    # Import inside the worker so the fork doesn't carry GPU tensors.
    from utils.env import TOMEnv
    env = TOMEnv(map_dir=map_dir, **env_kwargs)
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                conn.send(env.reset(**payload))
            elif cmd == "step":
                conn.send(env.step(payload))
            elif cmd == "close":
                break
    finally:
        conn.close()


class SubprocEnv:
    """
    One TOMEnv running in a dedicated subprocess, controlled via a Pipe.

    Async interface (send_step / recv) lets the caller overlap computation
    across all workers before collecting results.
    """

    def __init__(self, map_dir: str, **env_kwargs):
        parent_conn, child_conn = mp.Pipe()
        self._conn = parent_conn
        self._proc = mp.Process(
            target=_worker_fn,
            args=(child_conn, map_dir, env_kwargs),
            daemon=True,
        )
        self._proc.start()
        child_conn.close()   # only the worker needs its end

    # -- async interface ---------------------------------------------------
    def send_reset(self, **kwargs) -> None:
        self._conn.send(("reset", kwargs))

    def send_step(self, actions: dict) -> None:
        self._conn.send(("step", actions))

    def recv(self):
        return self._conn.recv()

    # -- synchronous convenience wrappers ----------------------------------
    def reset(self, **kwargs):
        self.send_reset(**kwargs)
        return self.recv()

    def step(self, actions: dict):
        self.send_step(actions)
        return self.recv()

    def close(self) -> None:
        try:
            self._conn.send(("close", None))
        except (BrokenPipeError, OSError):
            pass
        self._proc.join(timeout=5)
        if self._proc.is_alive():
            self._proc.terminate()
