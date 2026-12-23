from __future__ import annotations

from typing import Sequence

import numpy as np

from proposed.config.scenario import ScenarioConfig
from proposed.environment.types import NetworkState, RegionAction


def region_membership(state: NetworkState, cfg: ScenarioConfig) -> np.ndarray:
    region = np.floor(state.user_x / cfg.region_length_m).astype(np.int32)
    return np.clip(region, 0, cfg.num_regions - 1)


def initialize_state(cfg: ScenarioConfig) -> NetworkState:
    rng = np.random.default_rng(cfg.seed)
    user_x = np.empty(cfg.num_users, dtype=np.float64)
    for region in range(cfg.num_regions):
        start = region * cfg.region_length_m
        indices = slice(region * cfg.users_per_region, (region + 1) * cfg.users_per_region)
        user_x[indices] = rng.uniform(
            start + 0.05 * cfg.region_length_m,
            start + 0.95 * cfg.region_length_m,
            size=cfg.users_per_region,
        )
    return NetworkState(
        queue=np.full(cfg.num_users, cfg.initial_playback_queue, dtype=np.float64),
        user_x=user_x,
        user_speed=rng.uniform(
            cfg.vehicle_speed_min_mps,
            cfg.vehicle_speed_max_mps,
            size=cfg.num_users,
        ),
        battery_j=np.full(cfg.num_uavs, cfg.initial_battery_j, dtype=np.float64),
        uav_x=np.asarray(
            [cfg.depot_x(region) for region in range(cfg.num_regions)],
            dtype=np.float64,
        ),
        last_quality_index=np.full(cfg.num_users, -1, dtype=np.int32),
        last_stalled=np.zeros(cfg.num_users, dtype=bool),
    )


def validate_state(state: NetworkState, cfg: ScenarioConfig) -> None:
    user_shape = (cfg.num_users,)
    uav_shape = (cfg.num_uavs,)
    for name in (
        "queue",
        "user_x",
        "user_speed",
        "last_quality_index",
        "last_stalled",
    ):
        value = np.asarray(getattr(state, name))
        if value.shape != user_shape:
            raise ValueError(f"{name} shape must be {user_shape}, got {value.shape}")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} contains non-finite values")
    for name in ("battery_j", "uav_x"):
        value = np.asarray(getattr(state, name))
        if value.shape != uav_shape:
            raise ValueError(f"{name} shape must be {uav_shape}, got {value.shape}")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} contains non-finite values")
    if np.any(state.queue < -1e-9):
        raise ValueError("physical playback queue cannot be negative")
    if np.any(state.battery_j < -1e-9):
        raise ValueError("physical battery cannot be negative")
    if np.any(state.battery_j > cfg.battery_capacity_j + 1e-9):
        raise ValueError("battery exceeds capacity")
    if np.any(state.last_quality_index < -1) or np.any(
        state.last_quality_index >= cfg.num_quality_levels
    ):
        raise ValueError("last_quality_index is outside {-1, ..., K-1}")


def validate_region_action(
    action: RegionAction,
    region_users: Sequence[int],
    cfg: ScenarioConfig,
) -> None:
    users = set(int(user) for user in region_users)
    rsu = tuple(int(user) for user in action.rsu_users)
    uav = tuple(int(user) for user in action.uav_users)
    if action.hired not in (0, 1):
        raise ValueError("mu must be binary")
    if len(rsu) > cfg.rsu_capacity or len(set(rsu)) != len(rsu):
        raise ValueError("RSU capacity or duplicate assignment violation")
    if len(uav) > cfg.uav_capacity or len(set(uav)) != len(uav):
        raise ValueError("UAV capacity or duplicate assignment violation")
    if not set(rsu).issubset(users) or not set(uav).issubset(users):
        raise ValueError("cross-region association")
    if set(rsu).intersection(uav):
        raise ValueError("single-provider constraint violation")
    if action.hired == 0:
        if uav or action.point_index != -1:
            raise ValueError("unhired UAV must be at depot with no UAV users")
        return
    if not 0 <= action.point_index < len(cfg.candidate_offsets_m):
        raise ValueError("invalid hovering point")
