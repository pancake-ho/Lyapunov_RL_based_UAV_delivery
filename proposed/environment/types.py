from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from proposed.config.scenario import ScenarioConfig


@dataclass(frozen=True)
class RegionAction:
    """Frame action x_r=(mu, a, y, phi) for one RSU region."""

    region: int
    hired: int
    point_index: int
    rsu_users: tuple[int, ...]
    uav_users: tuple[int, ...]

    def target_x(self, cfg: ScenarioConfig) -> float:
        if self.hired == 0:
            return cfg.depot_x(self.region)
        return cfg.candidate_points(self.region)[self.point_index]


@dataclass
class NetworkState:
    """Physical state; Z is derived exactly as Q_tilde-Q."""

    queue: np.ndarray
    user_x: np.ndarray
    user_speed: np.ndarray
    battery_j: np.ndarray
    uav_x: np.ndarray
    last_quality_index: np.ndarray
    last_stalled: np.ndarray

    def copy(self) -> "NetworkState":
        return NetworkState(
            queue=self.queue.copy(),
            user_x=self.user_x.copy(),
            user_speed=self.user_speed.copy(),
            battery_j=self.battery_j.copy(),
            uav_x=self.uav_x.copy(),
            last_quality_index=self.last_quality_index.copy(),
            last_stalled=self.last_stalled.copy(),
        )


@dataclass(frozen=True)
class FrameTrace:
    rsu_fading: np.ndarray
    uav_fading: np.ndarray


@dataclass(frozen=True)
class ReturnDiagnostic:
    is_return_to_charge: bool
    relocation_energy_required_j: float
    arrival_energy_j: float
    depletion_before_arrival: bool
    reserve_breach_before_charge: bool
