from __future__ import annotations

"""Train two PPO policies or evaluate a matched policy pair."""

import json
import random
import sys
import time
import subprocess
import platform
import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np

from proposed.config.policy import PolicyConfig, parse_config
from proposed.environment.simulator import VideoEnv
from proposed.common.logger import HistoryLogger, jsonable
from proposed.environment.scheduling import sample_scheduling
from proposed.training.rollout import run_episode
from proposed.common.sources import source_hashes


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ModuleNotFoundError:
        pass


class RandomPolicy:
    """Uniform sampling over the feasible (masked) support; no torch needed."""

    name = "random"

    def __init__(self, seed: int, cfg=None, scheduling=False) -> None:
        self.rng = np.random.default_rng(seed)
        self.cfg, self.scheduling = cfg, scheduling
        self.update_count = 0

    def act(self, obs, masks, deterministic: bool = False):
        action = (sample_scheduling(masks, self.cfg, self.rng) if self.scheduling else
                  np.asarray([int(self.rng.choice(np.flatnonzero(m))) for m in masks], dtype=np.int64))
        return action, 0.0, 0.0, 0.0

    def act_batch(self, observations, masks, deterministic=False, uniforms=None):
        batch, heads = len(observations), len(masks)
        if uniforms is None:
            uniforms = self.rng.random((batch, heads))
        result = np.zeros((batch, heads), dtype=np.int64)
        for j, mask in enumerate(masks):
            for i in range(batch):
                choices = np.flatnonzero(mask[i])
                result[i, j] = choices[min(int(uniforms[i, j] * len(choices)), len(choices) - 1)]
        return result, np.zeros(batch), np.zeros(batch), np.zeros(batch)

    def value(self, obs) -> float:
        return 0.0


def save_resolved_config(cfg: PolicyConfig, args, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    payload = {"args": {k: v for k, v in vars(args).items() if v is not None}, "config": jsonable(asdict(cfg))}
    payload["config"]["distance_bin_edges_m"] = [x if np.isfinite(x) else None for x in cfg.distance_bin_edges_m]
    with open(root / "resolved_config.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main(argv=None) -> None:
    args, cfg = parse_config(argv)
    seed_all(cfg.seed)
    root = Path(args.output_dir) / args.run_name
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"run directory is nonempty; use a new --run-name: {root}")
    env = VideoEnv(cfg)
    if args.mode == "eval" and (not args.frame_checkpoint or not args.slot_checkpoint):
        raise ValueError("eval requires both checkpoints")
    loaded = {}

    if args.mode == "random":
        frame_agent = RandomPolicy(cfg.seed + 1, cfg, scheduling=True)
        slot_agent = RandomPolicy(cfg.seed + 2, cfg)
    else:
        import torch
        torch.set_num_threads(cfg.torch_num_threads)
        from proposed.models.ppo import PPOAgent

        frame_agent = PPOAgent(cfg.frame_obs_dim, cfg.frame_action_nvec, cfg, name="frame_ppo")
        slot_agent = PPOAgent(cfg.slot_obs_dim, cfg.slot_action_nvec, cfg, name="slot_ppo")
        if args.frame_checkpoint:
            loaded["frame"] = frame_agent.load(args.frame_checkpoint)
            print("loaded frame checkpoint:", loaded["frame"])
        if args.slot_checkpoint:
            loaded["slot"] = slot_agent.load(args.slot_checkpoint)
            print("loaded slot checkpoint:", loaded["slot"])
        if len(loaded) == 2 and loaded["frame"].get("pair_id") != loaded["slot"].get("pair_id"):
            raise ValueError("frame/slot checkpoints are from different saved pairs")

    save_resolved_config(cfg, args, root)
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    runtime = {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
               "mode": args.mode, "argv": list(argv) if argv is not None else sys.argv[1:],
               "base_commit": "a63b1da63addcb94e0f2e0bbe8b92dab5a9df318",
               "git_head": revision,
               "checkpoint_usage": "warm-start" if loaded and args.mode == "train" else args.mode,
               "checkpoint_sha256": {k: hashlib.sha256(Path(v).read_bytes()).hexdigest()
                    for k, v in {"frame": args.frame_checkpoint, "slot": args.slot_checkpoint}.items() if v}}
    try:
        import torch
        runtime.update(torch=torch.__version__, cuda=torch.version.cuda,
                       cuda_available=torch.cuda.is_available(), device=cfg.device,
                       gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    except ModuleNotFoundError:
        runtime["torch"] = None
    runtime["code_sha256"] = source_hashes()
    (root / "runtime.json").write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")
    logger = HistoryLogger(cfg, root)
    logger.event("run_start", {"schema": "scheduling-hppo-v2", "mode": args.mode,
                              "expected_episodes": cfg.train_episodes if args.mode == "train" else cfg.eval_episodes,
                              "episode_offset": cfg.episode_offset})

    try:
        print("--- Two-timescale PPO with DPP completion ---")
        print(f"regions={cfg.num_regions} users={cfg.num_users} J^R={cfg.rsu_capacity} J^U={cfg.uav_capacity} "
              f"frames={cfg.num_frames} slots/frame={cfg.frame_slots} points={cfg.num_candidate_points}")
        print(f"frame obs dim={cfg.frame_obs_dim} heads={len(cfg.frame_action_nvec)} | "
              f"slot obs dim={cfg.slot_obs_dim} heads={len(cfg.slot_action_nvec)}")
        print(f"reward mode={cfg.reward_mode} (CSI hidden from both agents); logs -> {root}")

        started = time.perf_counter()
        if args.mode == "train":
            dual = cfg.dual_init
            for ep in range(cfg.train_episodes):
                s = run_episode(env, frame_agent, slot_agent, cfg, logger, ep + cfg.episode_offset, dual, training=True, deterministic=False)
                if cfg.reward_mode == "objective_lagrangian":
                    dual = float(np.clip(dual + cfg.dual_lr * (s["z_constraint_mean"] - cfg.z_target_normalized), 0.0, cfg.dual_max))
                    s["dual_lambda_z"] = dual
                logger.log_episode(s)
                if ((ep + 1) % cfg.frame_update_every_episodes == 0 or ep == cfg.train_episodes - 1) and frame_agent.buffer_size() > 0:
                    metrics = frame_agent.update()
                    if metrics:
                        logger.event("frame_ppo_update", {"episode": ep + cfg.episode_offset, **metrics})
                        logger.debug(f"[FRAME PPO UPDATE] ep={ep} " + json.dumps(jsonable(metrics)))
                if (ep + 1) % cfg.save_every_episodes == 0 or ep == cfg.train_episodes - 1:
                    ck = root / args.checkpoint_dir
                    extra = {"episode": ep + cfg.episode_offset, "dual_lambda_z": dual,
                             "pair_id": f"{time.time_ns()}-ep{ep}-f{frame_agent.update_count}-s{slot_agent.update_count}"}
                    frame_agent.save(ck / f"frame_ep{ep + 1:05d}.pt", extra)
                    slot_agent.save(ck / f"slot_ep{ep + 1:05d}.pt", extra)
                    frame_agent.save(ck / "frame_latest.pt", extra)
                    slot_agent.save(ck / "slot_latest.pt", extra)
                print(f"EP {ep:04d} DPP/us={s['dpp_cost_per_user_slot']:8.3f} orig/us={s['original_cost_per_user_slot']:.4f} "
                      f"stall={s['stall_ratio']:.3f} served={s['served_user_ratio']:.3f} hire={s['hire_rate']:.3f} "
                      f"Zcost={s['z_constraint_mean']:.3f} proj={s['projection_events']} dual={dual:.3f} "
                      f"[{time.perf_counter() - started:.0f}s]", flush=True)
            if frame_agent.buffer_size() > 0:
                raise RuntimeError("unsaved final slow buffer; training did not flush correctly")
        else:
            if args.mode == "eval" and (not args.frame_checkpoint or not args.slot_checkpoint):
                raise ValueError("--mode eval requires --frame-checkpoint and --slot-checkpoint")
            rows = []
            for ep in range(cfg.eval_episodes):
                s = run_episode(env, frame_agent, slot_agent, cfg, logger, ep + cfg.episode_offset, cfg.dual_init, training=False,
                                deterministic=(cfg.deterministic_eval and args.mode == "eval"))
                logger.log_episode(s)
                rows.append(s)
                print(f"{args.mode.upper()} {ep:03d} DPP/us={s['dpp_cost_per_user_slot']:8.3f} orig/us={s['original_cost_per_user_slot']:.4f} "
                      f"stall={s['stall_ratio']:.3f} hire={s['hire_rate']:.3f} Q>Qe={s['q_gt_qe_rate']:.4f} "
                      f"viol(reserve,power)=({s['reserve_violations']},{s['power_violations']})", flush=True)
            if rows:
                for key in ("dpp_cost_per_user_slot", "original_cost_per_user_slot", "stall_ratio", "hire_rate"):
                    vals = np.asarray([r[key] for r in rows])
                    print(f"mean {key}: {vals.mean():.4f} (std {vals.std():.4f})")
        logger.event("run_end", {"status": "complete"})
        print(f"done in {time.perf_counter() - started:.1f}s; trace={root / 'trace.jsonl'} debug={root / 'debug.log'}")
    finally:
        logger.close()


if __name__ == "__main__":
    main(sys.argv[1:])
