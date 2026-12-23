"""Non-learning transmission rules, using mean fading and shared resource caps."""
import math
from proposed.environment.simulator import uav_link_capacity_bps
from proposed.environment.radio import rsu_link_capacity_bps
from proposed.environment.battery import battery_power_cap_w


def maximum_chunks(capacity_bps, quality, queue_cap, cfg):
    by_rate = int(math.floor(capacity_bps * cfg.slot_duration_s /
                             cfg.chunk_size_bits[quality] + 1e-9))
    return max(0, min(cfg.max_chunks_per_slot, queue_cap, by_rate))


def reserved_power(cfg):
    """Round down Pmax/Ju to the existing discrete power ladder; no new power action."""
    level = (cfg.uav_power_levels - 1) // cfg.uav_capacity
    return level, level / (cfg.uav_power_levels - 1) * cfg.uav_max_total_power_w


def projected_reserved_power(cfg, battery_j, remaining_slots):
    _, nominal = reserved_power(cfg)
    # Use the full reserved group count even when fewer users are scheduled.
    # The shared transition still performs its exact total-power projection.
    return min(nominal, battery_power_cap_w(battery_j, remaining_slots, cfg) / cfg.uav_capacity)


def rsu_request(cfg, distance, queue_cap):
    capacity = rsu_link_capacity_bps(distance, 1., cfg)
    for quality in reversed(range(cfg.num_quality_levels)):
        chunks = maximum_chunks(capacity, quality, queue_cap, cfg)
        if chunks:
            return chunks, quality
    return 0, 0


def uav_request(cfg, distance, quality, queue_cap, battery_j, remaining_slots):
    level, _ = reserved_power(cfg)
    power = projected_reserved_power(cfg, battery_j, remaining_slots)
    capacity, _ = uav_link_capacity_bps(distance, 1., power, cfg)
    chunks = maximum_chunks(capacity, quality, queue_cap, cfg)
    return chunks, quality if chunks else 0, level if chunks else 0


def definition(cfg):
    level, power = reserved_power(cfg)
    return dict(version="mean-channel-reserved-transmission-v2", mean_fading=1.,
        chunks="min(Lmax, queue admissibility, floor(mean capacity * slot seconds / chunk bits))",
        rsu="low-buffer scheduling; highest quality fitting at least one chunk, then maximum chunks",
        uav="low-buffer residual users; SAC quality; maximum chunks at mean fading",
        requested_power_level=level, requested_power_w_per_user=power,
        power="Pmax/Ju rounded down to common ladder; battery projection in shared transition",
        bandwidth="unchanged fixed reserved bandwidth WR/JR and WU/JU",
        delivery=cfg.delivery_mode, hidden_csi_used_for_decisions=False)
