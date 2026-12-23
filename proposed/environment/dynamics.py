from __future__ import annotations

import math

import numpy as np

from proposed.environment.types import FrameTrace
from proposed.config.scenario import ScenarioConfig


def generate_frame_trace(cfg: ScenarioConfig, seed: int) -> FrameTrace:
    rng = np.random.default_rng(int(seed))
    rsu = np.clip(
        rng.exponential(
            scale=1.0,
            size=(cfg.frame_slots, cfg.num_regions, cfg.num_users),
        ),
        0.05,
        10.0,
    )
    uav = np.clip(
        rng.exponential(
            scale=1.0,
            size=(
                cfg.frame_slots,
                cfg.num_regions,
                len(cfg.candidate_offsets_m),
                cfg.num_users,
            ),
        ),
        0.05,
        10.0,
    )
    return FrameTrace(rsu_fading=rsu, uav_fading=uav)


def validate_frame_trace(trace: FrameTrace, cfg: ScenarioConfig) -> None:
    expected_rsu = (cfg.frame_slots, cfg.num_regions, cfg.num_users)
    expected_uav = (
        cfg.frame_slots,
        cfg.num_regions,
        len(cfg.candidate_offsets_m),
        cfg.num_users,
    )
    if np.asarray(trace.rsu_fading).shape != expected_rsu:
        raise ValueError(f"rsu_fading must have shape {expected_rsu}")
    if np.asarray(trace.uav_fading).shape != expected_uav:
        raise ValueError(f"uav_fading must have shape {expected_uav}")


def update_playback_queue(
    queue_before: float,
    delivered_chunks: float,
    cfg: ScenarioConfig,
) -> tuple[float, float, float, float]:
    """Equations (3.9), (3.10), and (3.13), with an exact identity check.

    Returns ``(queue_after, z_before, z_after, actual_departure)``.
    ``Z`` is deliberately derived from the physical queue instead of stored as
    an independently drifting state variable.
    """

    q_before = float(queue_before)
    delivered = float(delivered_chunks)
    if q_before < -1e-9 or delivered < -1e-9:
        raise ValueError("queue and delivered chunks must be non-negative")
    actual_departure = min(q_before, cfg.playback_chunks_per_slot)
    queue_after = q_before - actual_departure + delivered
    z_before = cfg.large_queue_level - q_before
    z_after = cfg.large_queue_level - queue_after
    recurrence = z_before + actual_departure - delivered
    if not np.isclose(z_after, recurrence, rtol=0.0, atol=1e-9):
        raise RuntimeError("virtual/physical queue identity violation")
    return (
        float(queue_after),
        float(z_before),
        float(z_after),
        float(actual_departure),
    )


def max_queue_admissible_chunks(cfg: ScenarioConfig, z: float) -> int:
    """Largest integer delivery that keeps Q(t+1) <= Q^e.

    Because Z(t)=Q^e-Q(t), the physical queue is reconstructed from Z.
    Queue dynamics are
        Q(t+1) = Q(t) - min(Q(t), b) + d(t).
    """
    q_before = max(0.0, cfg.large_queue_level - float(z))
    actual_departure = min(q_before, cfg.playback_chunks_per_slot)
    available_room = (
        cfg.large_queue_level - (q_before - actual_departure)
    )
    cap = int(math.floor(available_room + 1e-9))
    return int(max(0, min(cfg.max_chunks_per_slot, cap)))
