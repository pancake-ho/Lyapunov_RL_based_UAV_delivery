"""Run one episode with a fixed frame assignment and slot-level decisions."""
from __future__ import annotations

import json
import numpy as np

from proposed.common.logger import HistoryLogger, jsonable
from proposed.config.policy import PolicyConfig
from proposed.environment.simulator import VideoEnv, frame_training_reward, slot_training_reward
from proposed.models.completion import FastPolicyCompletion


def run_episode(env: VideoEnv, frame_agent, slot_agent, cfg: PolicyConfig, logger: HistoryLogger,
                episode: int, dual: float, training: bool, deterministic: bool, *,
                completion_factory=FastPolicyCompletion) -> dict:
    env.reset(episode)
    M = cfg.num_regions
    dual_for_log = dual if cfg.reward_mode == "objective_lagrangian" else None
    pending_frame: dict[int, dict] = {}
    completion = completion_factory(cfg)
    slow_return = fast_return = completion_seconds = 0.0
    for r in range(cfg.num_frames):
        frame_obs = env.prepare_frame()
        frame_masks = {m: env.frame_action_masks(m) for m in range(M)}

        # ----- bootstrap the previous frame transition with V(s_{r}) of the new frame
        if training and pending_frame:
            for m, item in pending_frame.items():
                frame_agent.store(m, item["obs"], item["masks"], item["action"], item["logp"], item["value"],
                                  item["reward"], next_value=frame_agent.value(frame_obs[m]), done=False)
            pending_frame = {}

        raw_frame = {}
        frame_choice = {}
        for m in range(M):
            a, logp, v, _ = frame_agent.act(frame_obs[m], frame_masks[m], deterministic=deterministic)
            raw_frame[m] = a
            frame_choice[m] = (a, logp, v)
        completed, details = completion.select_all(env, raw_frame, slot_agent, deterministic)
        completion_seconds += sum(d["runtime_s"] for d in details.values())
        frame_info = env.begin_frame(raw_frame, completed, details)
        logger.log_frame_start(frame_info, obs=frame_obs, masks=frame_masks)

        slot_pending: dict[int, dict] = {}
        for t in range(cfg.frame_slots):
            slot_obs = {m: env.get_slot_obs(m) for m in range(M)}
            slot_masks = {m: env.slot_action_masks(m) for m in range(M)}
            # bootstrap previous slot transition with V(s_t) of the current slot state
            if training and slot_pending:
                for m, item in slot_pending.items():
                    slot_agent.store(m, item["obs"], item["masks"], item["action"], item["logp"], item["value"],
                                     item["reward"], next_value=slot_agent.value(slot_obs[m]), done=False)
                slot_pending = {}
            raw_slot = {}
            slot_choice = {}
            for m in range(M):
                a, logp, v, _ = slot_agent.act(slot_obs[m], slot_masks[m], deterministic=deterministic)
                raw_slot[m] = a
                slot_choice[m] = (a, logp, v)
            step = env.step_slot(raw_slot)
            env.assert_consistency()
            rewards = {}
            for m in range(M):
                base, tr = slot_training_reward(cfg, step.metrics[m], dual)
                rewards[m] = {"base": base, "training": tr}
                fast_return += tr
                a, logp, v = slot_choice[m]
                if training:
                    if step.frame_done:
                        # The slot trajectory ends at the frame boundary because the next
                        # frame action changes the fast feasible set (uav_hierarchical_ppo).
                        slot_agent.store(m, slot_obs[m], slot_masks[m], a, logp, v, tr, next_value=0.0, done=True)
                    else:
                        slot_pending[m] = {"obs": slot_obs[m], "masks": slot_masks[m], "action": a,
                                           "logp": logp, "value": v, "reward": tr}
            logger.log_slot(step.info, rewards=rewards, obs=slot_obs, masks=slot_masks, dual=dual_for_log)
            if cfg.console_log_every_slots > 0 and env.global_slot % cfg.console_log_every_slots == 0:
                tot = sum(step.metrics[m].dpp_slot_cost for m in range(M))
                print(f"ep={episode:04d} frame={r:03d} slot={t:02d} J_F={tot:9.2f} "
                      f"meanZ={np.mean(cfg.large_queue_level - env.state.queue):.2f} "
                      f"SoC={np.mean(env.state.battery_j) / cfg.battery_capacity_j:.4f}", flush=True)

        summary = step.info["frame_summary"]
        frame_rewards = {}
        for m in range(M):
            base, tr = frame_training_reward(cfg, summary["regions"][m], dual)
            frame_rewards[m] = {"base": base, "training": tr}
            slow_return += tr
            a, logp, v = frame_choice[m]
            if training:
                if r == cfg.num_frames - 1:
                    frame_agent.store(m, frame_obs[m], frame_masks[m], a, logp, v, tr, next_value=0.0, done=True)
                else:
                    pending_frame[m] = {"obs": frame_obs[m], "masks": frame_masks[m], "action": a,
                                        "logp": logp, "value": v, "reward": tr}
        logger.log_frame_end(summary, rewards=frame_rewards, dual=dual_for_log)

        if training and (r + 1) % cfg.slot_update_every_frames == 0 and slot_agent.buffer_size() > 0:
            metrics = slot_agent.update()
            if metrics:
                logger.event("slot_ppo_update", {"episode": episode, "frame": r, **metrics})
                logger.debug(f"[SLOT PPO UPDATE] ep={episode} frame={r} " + json.dumps(jsonable(metrics)))

    if training and slot_agent.buffer_size() > 0:
        metrics = slot_agent.update()
        if metrics:
            logger.event("slot_ppo_update", {"episode": episode, "frame": cfg.num_frames - 1, **metrics})
            logger.debug(f"[SLOT PPO UPDATE] ep={episode} frame={cfg.num_frames - 1} " + json.dumps(jsonable(metrics)))

    result = env.episode_summary()
    result["dual_lambda_z"] = dual
    result["slow_reward_sum"] = slow_return
    result["fast_reward_sum"] = fast_return
    result["completion_runtime_s"] = completion_seconds
    return result
