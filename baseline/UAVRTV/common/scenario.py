"""Observation-only scenario fingerprint using the same NDTVS pairing protocol.

Kept independent of NDTVS analysis imports so physical audits need no PyTorch.
"""
import hashlib
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


class PairingObserver:
    """Observe actual exogenous arrays; never change transitions or actions."""
    def add_arrays(self, tag, *arrays):
        self._scenario.update(tag.encode())
        for values in arrays:
            a = np.ascontiguousarray(values, dtype="<f8")
            require(np.isfinite(a).all(), "Nonfinite exogenous state")
            self._scenario.update(str(a.shape).encode())
            self._scenario.update(a.tobytes())

    def reset(self, episode=0, seed=None):
        super().reset(episode, seed)
        self._scenario = hashlib.sha256(f"{self.cfg.seed}:{episode}".encode())
        self._observed_slots = 0
        self.add_arrays("initial", self.state.user_x, self.state.user_speed)

    def prepare_frame(self):
        obs = super().prepare_frame()
        # Hash every potential RSU/UAV link, including unselected UAV points.
        self.add_arrays(f"frame:{self.frame}", self.trace.rsu_fading, self.trace.uav_fading)
        return obs

    def step_slot(self, actions):
        result = super().step_slot(actions)
        self.add_arrays(f"slot:{self._observed_slots}", self.state.user_x, self.state.user_speed)
        self._observed_slots += 1
        for rg in result.info["regions"].values():
            values = [rg[k] for k in ("total_requested_power_w", "total_executed_power_w",
                      "p_eff_w", "battery_before_j", "battery_after_j",
                      "hover_energy_j", "communication_energy_j")]
            require(np.isfinite(values).all(), "Nonfinite physical metric")
            require(rg["reserve_ok"], "Reserve violation")
            require(-1e-9 <= rg["total_executed_power_w"] <= rg["p_eff_w"] + 1e-9,
                    "Executed power violates feasibility")
        return result

    def episode_summary(self):
        row = super().episode_summary()
        row.update(scenario_sha256=self._scenario.hexdigest(),
                   observed_slots=self._observed_slots)
        return row
