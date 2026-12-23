"""Decision adapter only. Every physical transition uses the unchanged shared P3 code."""
import math
import numpy as np
from proposed.environment.dynamics import max_queue_admissible_chunks
from proposed.environment.simulator import VideoEnv
from proposed.environment.types import RegionAction
from proposed.environment.battery import battery_power_cap_w
from baseline.UAVRTV.common.scenario import PairingObserver
from baseline.UAVRTV.environment.transmission import rsu_request, uav_request


def token(value, count):
    return min(count - 1, max(0, int(math.floor((float(value) + 1) * .5 * count))))


class SharedUAVRTVEnv(PairingObserver, VideoEnv):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.obs_dim = 9 + 12 * self.N
        self.act_dim = 1 + self.N  # frame point + slot quality per user

    def priorities(self, m):
        ordered = sorted(self.region_users[m], key=lambda u: (self.state.queue[u], u))
        return tuple(ordered[:self.cfg.rsu_capacity]), tuple(
            ordered[self.cfg.rsu_capacity:self.cfg.rsu_capacity + self.cfg.uav_capacity])

    def observation(self, m, boundary):
        c, state = self.cfg, self.state
        rsu, candidates = self.priorities(m) if boundary else (
            self.region_actions[m].rsu_users, self.region_actions[m].uav_users)
        feasible = self.feasible_hover_points(m) if boundary else ()
        possible = bool(feasible) if boundary else bool(self.region_actions[m].hired)
        candidates = candidates if possible else ()
        hired = 0 if boundary else self.region_actions[m].hired
        slot = 0 if boundary else self.local_slot
        battery = float(state.battery_j[m])
        power = battery_power_cap_w(battery, self.T - slot, c) if hired else 0.
        head = [float(boundary), self.frame / c.num_frames, slot / self.T,
                float(hired), battery / c.battery_capacity_j, power / c.uav_max_total_power_w,
                (state.uav_x[m] - c.rsu_x(m)) / c.region_length_m,
                len(self.region_users[m]) / self.N, float(possible)]
        users = np.zeros((self.N, 12), dtype=np.float32)
        mask = np.zeros(self.act_dim, dtype=np.float32)
        mask[0] = float(boundary and len(feasible) > 1)
        for u in self.region_users[m]:
            q = float(state.queue[u])
            cap = max_queue_admissible_chunks(c, c.large_queue_level - q)
            users[u] = [1., float(u in rsu), float(u in candidates),
                q / c.large_queue_level, (c.large_queue_level - q) / c.large_queue_level,
                (state.user_x[u] - c.rsu_x(m)) / c.region_length_m,
                state.user_speed[u] / c.vehicle_speed_max_mps,
                (state.last_quality_index[u] + 1) / self.K,
                float(state.last_stalled[u]), cap / c.max_chunks_per_slot,
                abs(state.user_x[u] - c.rsu_x(m)) / c.region_length_m,
                abs(state.user_x[u] - state.uav_x[m]) / c.region_length_m]
            if u in candidates and cap > 0:
                mask[1 + u] = 1
        obs = np.concatenate((np.asarray(head, dtype=np.float32), users.ravel()))
        if not np.isfinite(obs).all():
            raise ValueError("Nonfinite SAC observation")
        return obs, mask

    def validate_action(self, action):
        if action.shape != (self.act_dim,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1 + 1e-6):
            raise ValueError("Invalid SAC continuous action")

    def start_from_sac(self, actions):
        raw, completed = {}, {}
        for m in self.regions:
            rsu, residual = self.priorities(m)
            feasible = self.feasible_hover_points(m)
            candidates = residual if feasible else ()
            a = np.asarray(actions[m])
            self.validate_action(a)
            hired = bool(feasible)  # Native UAVRTV has no learned hiring decision.
            point = feasible[token(a[0], len(feasible))] if hired else -1
            assoc = np.zeros(self.N, dtype=np.int64)
            assoc[list(rsu)], assoc[list(candidates)] = 1, 2
            raw[m] = assoc
            completed[m] = RegionAction(m, int(hired), point, tuple(sorted(rsu)),
                                       tuple(sorted(candidates)) if hired else ())
        return self.begin_frame(raw, completed)

    def requests(self, m, continuous):
        c, a = self.cfg, np.asarray(continuous)
        self.validate_action(a)
        raw = np.zeros(3 * self.N, dtype=np.int64)
        action = self.region_actions[m]
        for u in action.rsu_users:
            cap = max_queue_admissible_chunks(c, c.large_queue_level - float(self.state.queue[u]))
            raw[u], raw[self.N + u] = rsu_request(c, abs(c.rsu_x(m) - self.state.user_x[u]), cap)
        for u in action.uav_users:
            cap = max_queue_admissible_chunks(c, c.large_queue_level - float(self.state.queue[u]))
            quality = token(a[1 + u], self.K)
            raw[u], raw[self.N + u], raw[2 * self.N + u] = uav_request(
                c, abs(self.state.uav_x[m] - self.state.user_x[u]), quality, cap,
                float(self.state.battery_j[m]), self.T - self.local_slot)
        return raw
