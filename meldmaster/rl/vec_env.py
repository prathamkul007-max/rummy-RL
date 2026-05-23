from __future__ import annotations

import multiprocessing as mp
import os
from multiprocessing import shared_memory
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from meldmaster.env import NUM_ACTIONS, OBS_DIM, RummyEnv

_CMD_STEP = 0
_CMD_CLOSE = 1
_CMD_SYNC_WEIGHTS = 2
_CMD_SET_OPPONENT = 3


def _mp_context() -> mp.context.BaseContext:
    ctx_name = os.getenv("MELDMASTER_MP_CONTEXT")
    if ctx_name:
        return mp.get_context(ctx_name)
    return mp.get_context("spawn")


class _PolicyOpponent:

    def __init__(self, state_dict: dict, hidden_dim: int, policy_arch: str = "conv",
                 temperature: float = 0.5,
                 frozen: bool = False) -> None:
        import torch
        from meldmaster.rl.policy import build_policy

        self._model = build_policy(policy_arch=policy_arch, hidden_dim=hidden_dim)
        self._model.load_state_dict(state_dict)
        self._model.eval()
        self._temperature = temperature
        self._hidden_dim = hidden_dim
        self._policy_arch = policy_arch
        self._frozen = frozen

    def act(self, observation: dict) -> int:
        return self.act_batch([observation])[0]

    def act_batch(self, observations: list[dict]) -> list[int]:
        import torch

        obs_arr = np.stack([o["observation"].astype(np.float32) for o in observations])
        mask_arr = np.stack([o["action_mask"].astype(np.int8) for o in observations])
        obs_t = torch.from_numpy(obs_arr)
        mask_t = torch.from_numpy(mask_arr)
        with torch.no_grad():
            logits = self._model.actor_forward(obs_t)
            logits = self._model.masked_logits(logits, mask_t)
            if self._temperature > 0:
                probs = torch.softmax(logits / self._temperature, dim=-1)
                actions = torch.multinomial(probs, 1).squeeze(-1)
            else:
                actions = logits.argmax(dim=-1)
        return actions.tolist()

    def update_weights(self, state_dict: dict) -> None:
        self._model.load_state_dict(state_dict)
        self._model.eval()


def _advance_all_to_learner(
    envs: list[RummyEnv],
    opponent,
    learner: str,
    opp_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(envs)
    rewards = np.zeros(n, dtype=np.float32)
    dones = np.zeros(n, dtype=bool)
    obs_arr = np.empty((n, OBS_DIM), dtype=np.float32)
    mask_arr = np.empty((n, NUM_ACTIONS), dtype=np.int8)

    use_batch = hasattr(opponent, "act_batch")

    pending = list(range(n))
    max_iters = 200
    iters = 0

    while pending:
        iters += 1
        if iters > max_iters:
            for i in pending:
                envs[i].reset()
                obs_dict = envs[i].observe(learner)
                obs_arr[i] = obs_dict["observation"].astype(np.float32)
                mask_arr[i] = obs_dict["action_mask"].astype(np.int8)
                dones[i] = True
            break

        opp_obs_list: list[dict] = []
        opp_indices: list[int] = []

        for i in pending:
            env = envs[i]
            if all(env.terminations.values()):
                rewards[i] = float(env.rewards.get(learner, 0.0))
                dones[i] = True
                env.reset()
                obs_dict = env.observe(learner)
                obs_arr[i] = obs_dict["observation"].astype(np.float32)
                mask_arr[i] = obs_dict["action_mask"].astype(np.int8)
            elif env.agent_selection == learner:
                rewards[i] = float(env.rewards.get(learner, 0.0))
                obs_dict = env.observe(learner)
                obs_arr[i] = obs_dict["observation"].astype(np.float32)
                mask_arr[i] = obs_dict["action_mask"].astype(np.int8)
            else:
                opp_obs_list.append(env.observe(opp_name))
                opp_indices.append(i)

        if opp_obs_list:
            if use_batch:
                actions = opponent.act_batch(opp_obs_list)
            else:
                actions = [opponent.act(obs) for obs in opp_obs_list]
            for i, action in zip(opp_indices, actions):
                envs[i].step(action)

        pending = opp_indices

    return obs_arr, mask_arr, rewards, dones


def _load_weights_from_shm(shm_name: str, shm_size: int) -> dict:
    import torch
    import io

    shm = shared_memory.SharedMemory(name=shm_name, create=False)
    buf = bytes(shm.buf[:shm_size])
    shm.close()
    return torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)


def _make_opponent(name: str, kwargs: dict | None):
    from meldmaster.agents.random_agent import RandomAgent
    from meldmaster.agents.minscore_agent import MinScoreAgent
    from meldmaster.agents.mindistopp_agent import MinDistOppAgent
    from meldmaster.agents.minscoreopp_agent import MinScoreOppAgent

    _AGENT_MAP = {
        "RandomAgent": RandomAgent,
        "MinScoreAgent": MinScoreAgent,
        "MinDistOppAgent": MinDistOppAgent,
        "MinScoreOppAgent": MinScoreOppAgent,
    }

    if name == "_SelfPlay":
        import torch
        torch.set_num_threads(1)
        kw = kwargs or {}
        return _PolicyOpponent(
            kw["state_dict"], kw["hidden_dim"], kw.get("policy_arch", "conv"),
            kw.get("temperature", 0.5),
        )
    if name == "_SelfPlaySnap":
        import torch
        torch.set_num_threads(1)
        kw = kwargs or {}
        return _PolicyOpponent(
            kw["state_dict"], kw["hidden_dim"], kw.get("policy_arch", "conv"),
            kw.get("temperature", 0.5),
            frozen=True,
        )
    return _AGENT_MAP[name]()


def _batched_worker(
    pipe: Connection,
    env_seeds: list[int],
    opponent_name: str,
    opponent_kwargs: dict[str, Any] | None,
    shm_name: str | None,
    shm_size: int,
    hidden_dim: int,
    policy_arch: str,
    reward_shaping: bool = True,
) -> None:
    import torch
    torch.set_num_threads(1)

    n_local = len(env_seeds)
    learner = "player_0"
    opp_name = "player_1"

    envs = [RummyEnv(seed=s, reward_shaping=reward_shaping) for s in env_seeds]
    opponent = _make_opponent(opponent_name, opponent_kwargs)

    for env in envs:
        env.reset()
    obs_arr, mask_arr, _, _ = _advance_all_to_learner(envs, opponent, learner, opp_name)
    pipe.send((obs_arr, mask_arr))

    while True:
        try:
            cmd, data = pipe.recv()
        except (EOFError, OSError):
            return

        if cmd == _CMD_CLOSE:
            pipe.close()
            return

        if cmd == _CMD_SYNC_WEIGHTS:
            if isinstance(opponent, _PolicyOpponent) and not opponent._frozen and shm_name:
                actual_size = data
                state_dict = _load_weights_from_shm(shm_name, actual_size)
                opponent.update_weights(state_dict)
            continue

        if cmd == _CMD_SET_OPPONENT:
            new_name, new_kwargs = data
            if new_name == "_SelfPlay" and shm_name:
                new_kwargs = new_kwargs or {}
                if "state_dict" not in new_kwargs:
                    actual_size = new_kwargs.pop("shm_bytes", shm_size)
                    sd = _load_weights_from_shm(shm_name, actual_size)
                    new_kwargs["state_dict"] = sd
                    new_kwargs["hidden_dim"] = hidden_dim
                    new_kwargs["policy_arch"] = policy_arch
            opponent = _make_opponent(new_name, new_kwargs)
            for env in envs:
                env.reset()
            obs_arr, mask_arr, _, _ = _advance_all_to_learner(
                envs, opponent, learner, opp_name,
            )
            pipe.send((obs_arr, mask_arr))
            continue

        actions = data
        for i in range(n_local):
            envs[i].step(int(actions[i]))

        obs_arr, mask_arr, rewards, dones = _advance_all_to_learner(
            envs, opponent, learner, opp_name,
        )
        pipe.send((obs_arr, mask_arr, rewards, dones))


def _distribute_envs(n_envs: int, n_workers: int) -> list[int]:
    base = n_envs // n_workers
    remainder = n_envs % n_workers
    return [base + (1 if i < remainder else 0) for i in range(n_workers)]


class VecRummyEnv:

    def __init__(
        self,
        n_envs: int = 128,
        n_workers: int | None = None,
        opponent: str = "RandomAgent",
        opponent_kwargs: dict[str, Any] | None = None,
        base_seed: int = 42,
        hidden_dim: int = 256,
        policy_arch: str = "conv",
        reward_shaping: bool = True,
    ) -> None:
        self.n_envs = n_envs
        self.closed = False
        self._hidden_dim = hidden_dim
        self._policy_arch = policy_arch
        self._reward_shaping = reward_shaping

        if n_workers is None:
            n_workers = min(n_envs, os.cpu_count() or 4, 64)
        self.n_workers = n_workers
        self._envs_per_worker = _distribute_envs(n_envs, n_workers)
        self._opponent = opponent

        self._shm: shared_memory.SharedMemory | None = None
        self._shm_size = 0
        self._alloc_shared_memory()

        self._start_workers(opponent, opponent_kwargs, base_seed)

    def _alloc_shared_memory(self) -> None:
        import torch
        import io
        from meldmaster.rl.policy import build_policy

        dummy = build_policy(policy_arch=self._policy_arch, hidden_dim=self._hidden_dim)
        buf = io.BytesIO()
        torch.save(dummy.state_dict(), buf)
        needed = buf.tell()
        self._shm_size = int(needed * 1.2)
        self._shm = shared_memory.SharedMemory(create=True, size=self._shm_size)

    def _write_weights_to_shm(self, model) -> int:
        import torch
        import io

        buf = io.BytesIO()
        state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
        torch.save(state_dict, buf)
        nbytes = buf.tell()
        buf.seek(0)
        self._shm.buf[:nbytes] = buf.read()
        return nbytes

    def _start_workers(
        self,
        opponent: str,
        opponent_kwargs: dict | None,
        base_seed: int,
    ) -> None:
        ctx = _mp_context()
        self._parent_pipes: list[Connection] = []
        self._workers: list[mp.Process] = []

        shm_name = self._shm.name if self._shm else None

        offset = 0
        for w_i in range(self.n_workers):
            n_local = self._envs_per_worker[w_i]
            seeds = list(range(base_seed + offset, base_seed + offset + n_local))

            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(
                target=_batched_worker,
                args=(child_conn, seeds, opponent, opponent_kwargs,
                      shm_name, self._shm_size, self._hidden_dim, self._policy_arch,
                      self._reward_shaping),
                daemon=True,
            )
            p.start()
            child_conn.close()
            self._parent_pipes.append(parent_conn)
            self._workers.append(p)
            offset += n_local

        init_obs = []
        init_masks = []
        for pipe in self._parent_pipes:
            obs, masks = pipe.recv()
            init_obs.append(obs)
            init_masks.append(masks)

        self._obs = np.concatenate(init_obs)
        self._masks = np.concatenate(init_masks)

    def get_obs(self) -> tuple[np.ndarray, np.ndarray]:
        return self._obs, self._masks

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        offset = 0
        for pipe, n_local in zip(self._parent_pipes, self._envs_per_worker):
            pipe.send((_CMD_STEP, actions[offset:offset + n_local]))
            offset += n_local

        rewards = np.empty(self.n_envs, dtype=np.float32)
        dones = np.empty(self.n_envs, dtype=bool)

        offset = 0
        for pipe, n_local in zip(self._parent_pipes, self._envs_per_worker):
            obs, masks, rew, d = pipe.recv()
            self._obs[offset:offset + n_local] = obs
            self._masks[offset:offset + n_local] = masks
            rewards[offset:offset + n_local] = rew
            dones[offset:offset + n_local] = d
            offset += n_local

        return self._obs, self._masks, rewards, dones

    def set_opponent(self, opponent: str, opponent_kwargs: dict | None = None) -> None:
        self._opponent = opponent
        for pipe in self._parent_pipes:
            pipe.send((_CMD_SET_OPPONENT, (opponent, opponent_kwargs)))
        init_obs = []
        init_masks = []
        for pipe in self._parent_pipes:
            obs, masks = pipe.recv()
            init_obs.append(obs)
            init_masks.append(masks)
        self._obs = np.concatenate(init_obs)
        self._masks = np.concatenate(init_masks)

    def set_selfplay(self, model, temperature: float = 0.5) -> None:
        nbytes = self._write_weights_to_shm(model)
        self._opponent = "_SelfPlay"
        kw = {
            "shm_bytes": nbytes,
            "hidden_dim": self._hidden_dim,
            "policy_arch": self._policy_arch,
            "temperature": temperature,
        }
        for pipe in self._parent_pipes:
            pipe.send((_CMD_SET_OPPONENT, ("_SelfPlay", kw)))
        init_obs = []
        init_masks = []
        for pipe in self._parent_pipes:
            obs, masks = pipe.recv()
            init_obs.append(obs)
            init_masks.append(masks)
        self._obs = np.concatenate(init_obs)
        self._masks = np.concatenate(init_masks)

    def set_worker_opponents(
        self,
        assignments: list[tuple[str, dict | None]],
    ) -> None:
        assert len(assignments) == self.n_workers
        for pipe, (name, kw) in zip(self._parent_pipes, assignments):
            pipe.send((_CMD_SET_OPPONENT, (name, kw)))
        init_obs = []
        init_masks = []
        for pipe in self._parent_pipes:
            obs, masks = pipe.recv()
            init_obs.append(obs)
            init_masks.append(masks)
        self._obs = np.concatenate(init_obs)
        self._masks = np.concatenate(init_masks)

    def set_mixed_opponent(
        self,
        mix: dict[str, float],
        selfplay_model=None,
        snapshot_state_dicts: list[dict] | None = None,
        temperature: float = 0.5,
    ) -> None:
        names = list(mix.keys())
        fracs = [mix[k] for k in names]
        total_frac = sum(fracs)
        fracs = [f / total_frac for f in fracs]

        sp_shm_bytes = 0
        if "_SelfPlay" in mix and selfplay_model is not None:
            sp_shm_bytes = self._write_weights_to_shm(selfplay_model)

        counts = [0] * len(names)
        remaining = self.n_workers
        for idx, frac in enumerate(fracs[:-1]):
            counts[idx] = max(1, round(frac * self.n_workers))
            remaining -= counts[idx]
        counts[-1] = max(1, remaining)

        assignments: list[tuple[str, dict | None]] = []
        snap_cursor = 0
        for name, count in zip(names, counts):
            if name == "_SelfPlay":
                kw = {"shm_bytes": sp_shm_bytes, "hidden_dim": self._hidden_dim,
                       "policy_arch": self._policy_arch, "temperature": temperature}
                assignments.extend([(name, kw)] * count)
            elif name == "_SelfPlaySnap" and snapshot_state_dicts:
                for _ in range(count):
                    sd = snapshot_state_dicts[snap_cursor % len(snapshot_state_dicts)]
                    snap_cursor += 1
                    kw = {"state_dict": sd, "hidden_dim": self._hidden_dim,
                          "policy_arch": self._policy_arch, "temperature": temperature}
                    assignments.append((name, kw))
            else:
                assignments.extend([(name, None)] * count)

        while len(assignments) < self.n_workers:
            assignments.append(assignments[-1])
        assignments = assignments[:self.n_workers]

        self.set_worker_opponents(assignments)

    def update_selfplay_weights(self, model) -> None:
        nbytes = self._write_weights_to_shm(model)
        for pipe in self._parent_pipes:
            pipe.send((_CMD_SYNC_WEIGHTS, nbytes))

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for pipe in self._parent_pipes:
            try:
                pipe.send((_CMD_CLOSE, None))
                pipe.close()
            except (BrokenPipeError, OSError):
                pass
        for w in self._workers:
            w.join(timeout=10)
            if w.is_alive():
                w.terminate()
        if self._shm is not None:
            try:
                self._shm.close()
                self._shm.unlink()
            except (FileNotFoundError, OSError):
                pass
            self._shm = None

    def __del__(self) -> None:
        self.close()
