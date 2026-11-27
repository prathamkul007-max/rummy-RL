from __future__ import annotations

import math
import os
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch import nn

from meldmaster.env import OBS_DIM, NUM_ACTIONS, NUM_CARDS, ORACLE_DIM
from meldmaster.rl.policy import build_policy, resolve_policy_arch
from meldmaster.rl.vec_env import VecRummyEnv


@dataclass
class PPOConfig:
    n_envs: int = 512
    steps_per_env: int = 256

    ppo_epochs: int = 4
    mini_batch_size: int = 8192
    clip_eps: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    max_grad_norm: float = 0.5

    vf_coef: float = 0.25
    ent_coef: float = 0.08

    lr: float = 3e-4
    lr_end: float = 3e-5
    total_updates: int = 10000
    adam_eps: float = 1e-5
    warmup_updates: int = 50

    hidden_dim: int = 256
    policy_arch: str = "conv"
    belief_coef: float = 0.25  # aux opponent-hand BCE (oracle arch only)

    target_kl: float | None = 0.015

    selfplay_temperature: float = 0.5
    selfplay_sync_interval: int = 50
    selfplay_warmup_updates: int = 200

    snapshot_interval: int = 500
    snapshot_pool_size: int = 5

    pfsp_update_interval: int = 50
    pfsp_ema_alpha: float = 0.1
    pfsp_random_frac: float = 0.03
    pfsp_heuristic_wr: float = 0.5
    pfsp_selfplay_wr: float | None = None

    eval_interval: int = 100
    eval_games: int = 100

    log_every: int = 1
    save_interval: int = 200
    save_dir: str = "checkpoints"
    run_name: str = "rummy"
    use_wandb: bool = False
    wandb_project: str = "rummy"
    wandb_resume_step: int | None = None

    use_amp: bool = True

    bc_kl_coef: float = 0.05
    bc_kl_decay_updates: int = 500

    no_curriculum: bool = False
    no_shaping: bool = False

    seed: int = 42
    n_workers: int | None = None


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _lr_schedule(base_lr: float, end_lr: float, step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return base_lr * step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return end_lr + 0.5 * (base_lr - end_lr) * (1 + math.cos(math.pi * progress))


def _gae(
    rewards: np.ndarray, dones: np.ndarray, values: np.ndarray,
    gamma: float, lam: float, last_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    T, N = rewards.shape
    adv = np.zeros((T, N), dtype=np.float32)
    gae_val = np.zeros(N, dtype=np.float32)

    for t in range(T - 1, -1, -1):
        nonterminal = 1.0 - dones[t].astype(np.float32)
        next_val = last_values if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * nonterminal - values[t]
        gae_val = delta + gamma * lam * nonterminal * gae_val
        adv[t] = gae_val

    return adv, adv + values


def _collect_rollout(
    model: nn.Module, vec_env: VecRummyEnv, cfg: PPOConfig, dev: torch.device,
) -> dict[str, np.ndarray]:
    N = vec_env.n_envs
    T = cfg.steps_per_env
    amp_enabled = cfg.use_amp and dev.type == "cuda"

    obs_buf = np.zeros((T, N, OBS_DIM), dtype=np.float32)
    mask_buf = np.zeros((T, N, NUM_ACTIONS), dtype=np.int8)
    oracle_buf = np.zeros((T, N, ORACLE_DIM), dtype=np.float32)
    act_buf = np.zeros((T, N), dtype=np.int64)
    logp_buf = np.zeros((T, N), dtype=np.float32)
    val_buf = np.zeros((T, N), dtype=np.float32)
    rew_buf = np.zeros((T, N), dtype=np.float32)
    done_buf = np.zeros((T, N), dtype=bool)

    use_pinned = amp_enabled
    if use_pinned:
        _obs_pin  = torch.zeros(N, OBS_DIM,     dtype=torch.float32).pin_memory()
        _mask_pin = torch.zeros(N, NUM_ACTIONS,  dtype=torch.int8).pin_memory()
        _obs_np   = _obs_pin.numpy()
        _mask_np  = _mask_pin.numpy()

    model.eval()

    for t in range(T):
        obs, masks = vec_env.get_obs()
        obs_buf[t] = obs
        mask_buf[t] = masks
        oracle_buf[t] = vec_env.get_oracle()
        oracle_t = torch.from_numpy(oracle_buf[t]).to(dev)

        if use_pinned:
            np.copyto(_obs_np,  obs)
            np.copyto(_mask_np, masks)
            obs_t  = _obs_pin.to(dev,  non_blocking=True)
            mask_t = _mask_pin.to(dev, non_blocking=True)
        else:
            obs_t  = torch.from_numpy(obs).to(dev)
            mask_t = torch.from_numpy(masks).to(dev)

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_enabled):
            logits, values = model(obs_t, oracle_t)
            logits = model.masked_logits(logits, mask_t)
            dist = torch.distributions.Categorical(logits=logits)
            actions = dist.sample()
            log_probs = dist.log_prob(actions)

        act_buf[t] = actions.cpu().numpy()
        logp_buf[t] = log_probs.cpu().numpy()
        val_buf[t] = values.cpu().numpy()

        _, _, rewards, dones = vec_env.step(act_buf[t])
        rew_buf[t] = rewards
        done_buf[t] = dones

    obs, masks = vec_env.get_obs()
    if use_pinned:
        np.copyto(_obs_np, obs)
        boot_t = _obs_pin.to(dev, non_blocking=True)
    else:
        boot_t = torch.from_numpy(obs).to(dev)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_enabled):
        boot_oracle = torch.from_numpy(vec_env.get_oracle()).to(dev)
        last_values = model.critic_forward(boot_t, boot_oracle).float().cpu().numpy()
    last_values[done_buf[-1]] = 0.0

    adv, returns = _gae(rew_buf, done_buf, val_buf, cfg.gamma, cfg.gae_lambda, last_values)

    total = T * N
    flat = {
        "obs": obs_buf.reshape(total, -1),
        "mask": mask_buf.reshape(total, -1),
        "oracle": oracle_buf.reshape(total, -1),
        "act": act_buf.reshape(total),
        "logp": logp_buf.reshape(total),
        "val": val_buf.reshape(total),
        "ret": returns.reshape(total),
        "adv": adv.reshape(total),
        "rew": rew_buf.reshape(total),
        "done": done_buf.reshape(total),
    }
    flat["adv"] = (flat["adv"] - flat["adv"].mean()) / (flat["adv"].std() + 1e-8)
    return flat


def _ppo_update(
    model: nn.Module, opt: Adam, batch: dict[str, np.ndarray],
    cfg: PPOConfig, dev: torch.device, scaler: torch.amp.GradScaler | None,
    bc_policy: nn.Module | None = None,
    bc_kl_coef: float = 0.0,
) -> dict[str, float]:
    obs = torch.from_numpy(batch["obs"]).to(dev)
    mask = torch.from_numpy(batch["mask"]).to(dev)
    oracle = torch.from_numpy(batch["oracle"]).to(dev)
    has_belief = getattr(model, "has_belief", False)
    act = torch.from_numpy(batch["act"]).to(dev)
    old_logp = torch.from_numpy(batch["logp"]).to(dev)
    old_val = torch.from_numpy(batch["val"]).to(dev)
    ret = torch.from_numpy(batch["ret"]).to(dev)
    adv = torch.from_numpy(batch["adv"]).to(dev)

    n = obs.shape[0]
    idx = np.arange(n)
    amp_enabled = cfg.use_amp and dev.type == "cuda"

    totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}
    if has_belief:
        totals.update(belief_bce=0.0, belief_recall13=0.0)
    n_updates = 0

    model.train()
    for _epoch in range(cfg.ppo_epochs):
        np.random.shuffle(idx)
        epoch_kl = 0.0
        epoch_count = 0

        for start in range(0, n, cfg.mini_batch_size):
            mb = idx[start:start + cfg.mini_batch_size]

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                if has_belief:
                    logits, value, belief_logits = model.forward_all(obs[mb], oracle[mb])
                else:
                    logits, value = model(obs[mb], oracle[mb])
                logits = model.masked_logits(logits, mask[mb])
                dist = torch.distributions.Categorical(logits=logits)
                new_logp = dist.log_prob(act[mb])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logp - old_logp[mb])
                surr1 = ratio * adv[mb]
                surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv[mb]
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = ((value - ret[mb]) ** 2).mean()

                loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

                if has_belief:
                    opp_hand = oracle[mb, :NUM_CARDS]
                    belief_bce = F.binary_cross_entropy_with_logits(belief_logits.float(), opp_hand.float())
                    loss = loss + cfg.belief_coef * belief_bce

                if bc_policy is not None and bc_kl_coef > 0:
                    with torch.no_grad():
                        bc_logits = bc_policy.actor_forward(obs[mb])
                        bc_logits = bc_policy.masked_logits(bc_logits, mask[mb])
                        bc_log_probs = F.log_softmax(bc_logits, dim=-1)
                    curr_log_probs = F.log_softmax(logits, dim=-1)
                    kl = F.kl_div(curr_log_probs, bc_log_probs.exp(), reduction="batchmean")
                    loss = loss + bc_kl_coef * kl

            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()

            with torch.no_grad():
                approx_kl = (old_logp[mb] - new_logp).mean().item()

            totals["policy_loss"] += policy_loss.item()
            totals["value_loss"] += value_loss.item()
            totals["entropy"] += entropy.item()
            totals["approx_kl"] += approx_kl
            if has_belief:
                with torch.no_grad():
                    top = belief_logits.float().topk(13, dim=-1).indices
                    recall = opp_hand.gather(1, top).sum(-1) / opp_hand.sum(-1).clamp(min=1)
                totals["belief_bce"] += belief_bce.item()
                totals["belief_recall13"] += recall.mean().item()
            n_updates += 1
            epoch_kl += approx_kl
            epoch_count += 1

        if cfg.target_kl is not None and epoch_count > 0:
            if epoch_kl / epoch_count > cfg.target_kl:
                break

    for k in totals:
        totals[k] /= max(n_updates, 1)
    return totals


def _evaluate(model: nn.Module, opponent: str, n_games: int, dev: torch.device) -> dict[str, float]:
    from meldmaster.env import RummyEnv
    from meldmaster.agents.random_agent import RandomAgent
    from meldmaster.agents.minscore_agent import MinScoreAgent
    from meldmaster.agents.mindistopp_agent import MinDistOppAgent
    from meldmaster.agents.minscoreopp_agent import MinScoreOppAgent

    _MAP = {"RandomAgent": RandomAgent, "MinScoreAgent": MinScoreAgent,
            "MinDistOppAgent": MinDistOppAgent, "MinScoreOppAgent": MinScoreOppAgent}

    opp = _MAP[opponent]()
    env = RummyEnv(seed=9999)
    model.eval()

    wins = losses = draws = 0
    for _ in range(n_games):
        env.reset()
        while not all(env.terminations.values()):
            agent = env.agent_selection
            obs_dict = env.observe(agent)
            if agent == "player_0":
                obs_t = torch.from_numpy(obs_dict["observation"].astype(np.float32)).unsqueeze(0).to(dev)
                mask_t = torch.from_numpy(obs_dict["action_mask"].astype(np.int8)).unsqueeze(0).to(dev)
                with torch.no_grad():
                    logits = model.actor_forward(obs_t)
                    logits = model.masked_logits(logits, mask_t)
                    action = int(logits.argmax(dim=-1).item())
            else:
                action = opp.act(obs_dict)
            env.step(action)

        r = env.rewards.get("player_0", 0.0)
        if r > 0: wins += 1
        elif r < 0: losses += 1
        else: draws += 1

    total = max(n_games, 1)
    return {"win_rate": wins / total, "loss_rate": losses / total, "draw_rate": draws / total}


class _GracefulShutdown:
    def __init__(self):
        self.shutdown_requested = False
        self._orig = signal.getsignal(signal.SIGINT)

    def __enter__(self):
        signal.signal(signal.SIGINT, self._handle)
        signal.signal(signal.SIGTERM, self._handle)
        return self

    def __exit__(self, *_):
        signal.signal(signal.SIGINT, self._orig)

    def _handle(self, *_):
        print("\n[shutdown] finishing current update...")
        self.shutdown_requested = True


def _save(model, opt, cfg, path, update, scaler=None, wandb_run_id=None):
    data = {
        "model_state": model.state_dict(),
        "optimizer_state": opt.state_dict(),
        "config": cfg.__dict__,
        "completed_updates": update,
    }
    if scaler is not None:
        data["scaler_state"] = scaler.state_dict()
    if wandb_run_id is not None:
        data["wandb_run_id"] = wandb_run_id
    torch.save(data, path)


def _pfsp_mix(win_rates: dict[str, float], cfg: PPOConfig) -> dict[str, float]:
    mix: dict[str, float] = {}
    remaining = 1.0

    if cfg.pfsp_random_frac > 0:
        mix["RandomAgent"] = cfg.pfsp_random_frac
        remaining -= cfg.pfsp_random_frac

    pool = list(win_rates.keys())
    weights = {opp: max(1.0 - win_rates[opp], 0.05) for opp in pool}
    total_w = sum(weights.values())
    for opp in pool:
        mix[opp] = remaining * weights[opp] / total_w

    return mix


def train_ppo(cfg: PPOConfig, resume_checkpoint: dict | None = None) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    dev = _device()
    print(f"[init] device={dev}")

    cfg.policy_arch = resolve_policy_arch(cfg.policy_arch)
    model = build_policy(policy_arch=cfg.policy_arch, hidden_dim=cfg.hidden_dim).to(dev)
    print(f"[init] params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"[init] policy_arch={cfg.policy_arch}")

    opt = Adam(model.parameters(), lr=cfg.lr, eps=cfg.adam_eps)

    scaler = None
    if cfg.use_amp and dev.type == "cuda":
        scaler = torch.amp.GradScaler("cuda")

    start_update = 1
    wandb_run_id = None

    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state"])
        if "optimizer_state" in resume_checkpoint:
            opt.load_state_dict(resume_checkpoint["optimizer_state"])
        if scaler and "scaler_state" in resume_checkpoint:
            scaler.load_state_dict(resume_checkpoint["scaler_state"])
        if "completed_updates" in resume_checkpoint:
            start_update = resume_checkpoint["completed_updates"] + 1
        if "wandb_run_id" in resume_checkpoint:
            wandb_run_id = resume_checkpoint["wandb_run_id"]
        print(f"[resume] starting at update {start_update}")

    bc_policy = None
    if resume_checkpoint is not None and "bc_accuracy" in resume_checkpoint:
        bc_policy = build_policy(policy_arch=cfg.policy_arch, hidden_dim=cfg.hidden_dim).to(dev)
        bc_policy.load_state_dict(resume_checkpoint["model_state"])
        bc_policy.eval()
        for p in bc_policy.parameters():
            p.requires_grad_(False)
        print(f"[bc] KL anchor loaded (acc={resume_checkpoint['bc_accuracy']:.1%}), "
              f"coef={cfg.bc_kl_coef} → 0 over {cfg.bc_kl_decay_updates} updates")
    else:
        bc_policy = None

    raw_model = model
    use_torch_compile = (
        dev.type == "cuda"
        and hasattr(torch, "compile")
        and os.getenv("MELDMASTER_TORCH_COMPILE", "0") == "1"
    )
    if use_torch_compile:
        try:
            import triton
            model = torch.compile(model)
            print("[init] torch.compile enabled")
        except ImportError:
            print("[init] torch.compile skipped (triton not installed)")
    elif dev.type == "cuda" and hasattr(torch, "compile"):
        print("[init] torch.compile disabled (set MELDMASTER_TORCH_COMPILE=1 to enable)")

    wandb = None
    if cfg.use_wandb:
        try:
            import wandb as _wandb
            kw = dict(project=cfg.wandb_project, name=cfg.run_name, config=cfg.__dict__)
            if wandb_run_id:
                if cfg.wandb_resume_step is not None:
                    try:
                        api = _wandb.Api()
                        old_run = api.run(f"{cfg.wandb_project}/{wandb_run_id}")
                        old_run.delete()
                        print(f"[wandb] deleted old run {wandb_run_id} (data after step {cfg.wandb_resume_step} cleared)")
                    except Exception as del_err:
                        print(f"[wandb] could not delete old run {wandb_run_id}: {del_err}")
                else:
                    kw["id"] = wandb_run_id
                    kw["resume"] = "allow"
            _wandb.init(**kw)
            wandb_run_id = _wandb.run.id
            wandb = _wandb
        except Exception as e:
            print(f"[warn] wandb init failed: {e}")

    vec_env = VecRummyEnv(
        n_envs=cfg.n_envs, base_seed=cfg.seed,
        hidden_dim=cfg.hidden_dim,
        policy_arch=cfg.policy_arch,
        n_workers=cfg.n_workers,
        reward_shaping=not cfg.no_shaping,
    )

    if cfg.no_curriculum:
        pfsp_win_rates: dict[str, float] = {}
        snapshot_pool: list[dict] = []
        _last_pfsp_mix: dict[str, float] = {"MinScoreAgent": 0.5, "MinScoreOppAgent": 0.5}
        vec_env.set_mixed_opponent(_last_pfsp_mix)
        print(f"[no-curriculum] fixed opponents: MinScoreAgent(50%) + MinScoreOppAgent(50%)")
    else:
        if bc_policy is not None:
            pfsp_win_rates = {
                "MinScoreAgent": 0.5, "MinScoreOppAgent": 0.5, "_SelfPlay": 0.5,
            }
        else:
            pfsp_win_rates = {
                "MinScoreAgent": cfg.pfsp_heuristic_wr,
                "MinScoreOppAgent": cfg.pfsp_heuristic_wr,
            }
            if cfg.pfsp_selfplay_wr is not None:
                pfsp_win_rates["_SelfPlay"] = cfg.pfsp_selfplay_wr
                print(f"[pfsp] self-play added immediately (wr={cfg.pfsp_selfplay_wr:.2f}, heuristic wr={cfg.pfsp_heuristic_wr:.2f})")
        snapshot_pool = []
        _last_pfsp_mix = {}

    def _apply_pfsp(update: int, force: bool = False) -> None:
        nonlocal _last_pfsp_mix
        if cfg.no_curriculum:
            return
        if not force and update % cfg.pfsp_update_interval != 0:
            return
        mix = _pfsp_mix(pfsp_win_rates, cfg)
        if mix == _last_pfsp_mix and not force:
            return
        _last_pfsp_mix = dict(mix)
        has_sp = "_SelfPlay" in mix or "_SelfPlaySnap" in mix
        snaps = snapshot_pool if "_SelfPlaySnap" in mix else None
        if has_sp:
            vec_env.set_mixed_opponent(mix, selfplay_model=raw_model,
                                       snapshot_state_dicts=snaps,
                                       temperature=cfg.selfplay_temperature)
        else:
            vec_env.set_mixed_opponent(mix)
        label = " + ".join(f"{k}({v:.0%})" for k, v in mix.items())
        print(f"[pfsp] u={update}: {label}")

    if not cfg.no_curriculum:
        _apply_pfsp(start_update, force=True)

    if cfg.no_curriculum:
        pool_desc = "MinScoreAgent+MinScoreOppAgent (fixed, no self-play)"
    elif bc_policy is not None:
        pool_desc = "MinScoreAgent+MinScoreOppAgent+SelfPlay(BC)"
    else:
        pool_desc = f"MinScoreAgent+MinScoreOppAgent+SelfPlay(after u={cfg.selfplay_warmup_updates})"
    print(f"[init] {cfg.n_envs} envs, PFSP pool={pool_desc}, "
          f"batch={cfg.n_envs * cfg.steps_per_env}")

    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    total_steps = 0
    t_start = time.time()
    interrupted = False
    last_ckpt = None
    update = start_update - 1

    with _GracefulShutdown() as shutdown:
        try:
            for update in range(start_update, cfg.total_updates + 1):
                if shutdown.shutdown_requested:
                    interrupted = True
                    break

                lr = _lr_schedule(cfg.lr, cfg.lr_end, update, cfg.total_updates, cfg.warmup_updates)
                for pg in opt.param_groups:
                    pg["lr"] = lr

                bc_kl_coef = (
                    cfg.bc_kl_coef * max(0.0, 1.0 - update / cfg.bc_kl_decay_updates)
                    if bc_policy is not None else 0.0
                )

                t0 = time.time()
                rollout = _collect_rollout(model, vec_env, cfg, dev)
                t_roll = time.time() - t0
                batch_size = rollout["obs"].shape[0]
                total_steps += batch_size

                t0 = time.time()
                metrics = _ppo_update(model, opt, rollout, cfg, dev, scaler, bc_policy, bc_kl_coef)
                t_upd = time.time() - t0

                if not cfg.no_curriculum and update % cfg.selfplay_sync_interval == 0:
                    if "_SelfPlay" in _last_pfsp_mix:
                        vec_env.update_selfplay_weights(raw_model)

                if not cfg.no_curriculum and update % cfg.snapshot_interval == 0:
                    sd = {k: v.cpu().clone() for k, v in raw_model.state_dict().items()}
                    snapshot_pool.append(sd)
                    if len(snapshot_pool) > cfg.snapshot_pool_size:
                        snapshot_pool.pop(0)
                    if "_SelfPlaySnap" not in pfsp_win_rates and len(snapshot_pool) >= 1:
                        pfsp_win_rates["_SelfPlaySnap"] = 0.5
                        print(f"[pfsp] u={update}: snapshot pool added ({len(snapshot_pool)} snapshots)")

                raw = rollout["rew"]
                done = rollout["done"]
                terminal_rew = raw[done]
                n_episodes = int(done.sum())
                wins = int((terminal_rew > 0).sum())
                losses = int((terminal_rew < 0).sum())
                draws = int((terminal_rew == 0).sum())
                train_win_rate = wins / max(n_episodes, 1)
                mean_terminal_rew = float(terminal_rew.mean()) if n_episodes > 0 else 0.0
                sps = batch_size / (t_roll + t_upd)

                if update % cfg.log_every == 0:
                    print(
                        f"[u={update:05d}] "
                        f"r_step={raw.mean():+.4f} r_term={mean_terminal_rew:+.4f} "
                        f"wr={train_win_rate:.1%} w/l/d={wins}/{losses}/{draws} ep={n_episodes} "
                        f"pl={metrics['policy_loss']:+.5f} vl={metrics['value_loss']:.5f} "
                        f"ent={metrics['entropy']:.3f} kl={metrics['approx_kl']:.5f} "
                        + (f"bel_r13={metrics['belief_recall13']:.1%} " if "belief_recall13" in metrics else "")
                        + f"lr={lr:.2e} sps={sps:.0f} [{time.time()-t_start:.0f}s]"
                    )

                if not cfg.no_curriculum:
                    sp_frac = _last_pfsp_mix.get("_SelfPlay", 0.0) + _last_pfsp_mix.get("_SelfPlaySnap", 0.0)
                    if sp_frac > 0 and ("_SelfPlay" in _last_pfsp_mix or "_SelfPlaySnap" in _last_pfsp_mix):
                        alpha = cfg.pfsp_ema_alpha
                        if "_SelfPlay" in pfsp_win_rates:
                            pfsp_win_rates["_SelfPlay"] = (
                                (1 - alpha) * pfsp_win_rates["_SelfPlay"] + alpha * train_win_rate
                            )
                        if "_SelfPlaySnap" in pfsp_win_rates:
                            pfsp_win_rates["_SelfPlaySnap"] = (
                                (1 - alpha) * pfsp_win_rates["_SelfPlaySnap"] + alpha * train_win_rate
                            )

                if wandb is not None:
                    wandb.log({
                        "update": update, "total_steps": total_steps, "lr": lr,
                        "train/mean_step_reward": float(raw.mean()),
                        "train/mean_terminal_reward": mean_terminal_rew,
                        "train/win_rate": train_win_rate,
                        "train/wins": wins,
                        "train/losses": losses,
                        "train/draws": draws,
                        "train/n_episodes": n_episodes,
                        "sps": sps,
                        **{f"pfsp_wr/{k}": v for k, v in pfsp_win_rates.items()},
                        **metrics,
                    }, step=update)

                if update % cfg.eval_interval == 0:
                    result_ms = _evaluate(raw_model, "MinScoreAgent", cfg.eval_games, dev)
                    result_md = _evaluate(raw_model, "MinScoreOppAgent", cfg.eval_games, dev)
                    wr_ms = result_ms["win_rate"]
                    wr_md = result_md["win_rate"]
                    print(f"  [eval] vs MinScoreAgent:   win={wr_ms:.1%} "
                          f"loss={result_ms['loss_rate']:.1%} draw={result_ms['draw_rate']:.1%}")
                    print(f"  [eval] vs MinScoreOppAgent: win={wr_md:.1%} "
                          f"loss={result_md['loss_rate']:.1%} draw={result_md['draw_rate']:.1%}")

                    alpha = cfg.pfsp_ema_alpha
                    if "MinScoreAgent" in pfsp_win_rates:
                        pfsp_win_rates["MinScoreAgent"] = (
                            (1 - alpha) * pfsp_win_rates["MinScoreAgent"] + alpha * wr_ms
                        )
                    if "MinScoreOppAgent" in pfsp_win_rates:
                        pfsp_win_rates["MinScoreOppAgent"] = (
                            (1 - alpha) * pfsp_win_rates["MinScoreOppAgent"] + alpha * wr_md
                        )

                    if wandb is not None:
                        wandb.log({
                            "eval/MinScoreAgent/win_rate": wr_ms,
                            "eval/MinScoreAgent/loss_rate": result_ms["loss_rate"],
                            "eval/MinScoreOppAgent/win_rate": wr_md,
                            "eval/MinScoreOppAgent/loss_rate": result_md["loss_rate"],
                        }, step=update)

                    if not cfg.no_curriculum and "_SelfPlay" not in pfsp_win_rates and update >= cfg.selfplay_warmup_updates:
                        pfsp_win_rates["_SelfPlay"] = 0.5
                        print(f"[pfsp] u={update}: self-play added to pool")

                _apply_pfsp(update)

                if update % cfg.save_interval == 0:
                    path = save_dir / f"{cfg.run_name}_u{update}.pt"
                    _save(raw_model, opt, cfg, path, update, scaler, wandb_run_id)
                    last_ckpt = path

            if not interrupted:
                path = save_dir / f"{cfg.run_name}_final.pt"
                _save(raw_model, opt, cfg, path, update, scaler, wandb_run_id)
                last_ckpt = path
            else:
                path = save_dir / f"{cfg.run_name}_interrupted_u{update - 1}.pt"
                _save(raw_model, opt, cfg, path, update - 1, scaler, wandb_run_id)
                last_ckpt = path
                print(f"[shutdown] saved {path}")

        finally:
            vec_env.close()
            if wandb is not None:
                wandb.finish()

    elapsed = time.time() - t_start
    print(f"\n[done] {total_steps:,} steps in {elapsed:.0f}s ({total_steps/max(elapsed,1):.0f} sps)")
    return {"checkpoint": str(last_ckpt), "device": str(dev), "total_steps": total_steps}
