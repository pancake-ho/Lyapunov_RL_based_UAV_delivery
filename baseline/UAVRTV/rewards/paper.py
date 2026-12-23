"""Literal Eq.11--14 terms, with documented common-scenario boundary mappings."""
import math
import numpy as np
from baseline.NDTVS.rewards.qoe import PSNR_DB

COMPONENTS = ("quality_gain", "switch_penalty", "delay_penalty", "energy_penalty", "hiring_penalty")


def definition(s, cfg):
    return dict(version="uavrtv-literal-delay-propulsion-hiring-v2", psnr_db=list(PSNR_DB),
        beta=s.BETA, delta_per_bps=s.DELTA, phi_per_second=s.PHI, varsigma_per_joule=s.VARSIGMA,
        lambda_h=cfg.lambda_h, hiring_cost_per_frame=cfg.hiring_cost_per_frame, scale=s.REWARD_SCALE,
        encoding_time_s=s.ENCODING_TIME_S, decoding_time_s=s.DECODING_TIME_S,
        quality="PSNR/PSNRmax once per successful user-slot; no chunk-count multiplication",
        switching="absolute bitrate change between successful deliveries; first delivery has zero switching",
        delay="literal Eq.12: slot seconds - (requested batch bits / actual capacity + encoding + decoding); no clipping",
        delay_payload="requested chunks * selected quality chunk bits, including failed batches",
        idle="no request has zero quality, switching and delay terms; zero-capacity attempted request raises",
        energy="common relocation+hover propulsion only; RF energy remains in physical battery, outside reward",
        hiring="always hire when feasible; lambda_h*c_h once per hired frame, including consecutive frames; no V multiplier",
        scope="every region member is logged; video terms use attempts/successes as specified",
        common_metric_note="paper_qoe_per_user_slot is the shared NDTVS observer, not this UAVRTV training reward")


def delay_seconds(user, cfg, s):
    if not user["req_chunks"]:
        return 0.
    capacity = float(user["capacity_bps"])
    if capacity <= 0 or not math.isfinite(capacity):
        raise ValueError("Literal Eq.12 is undefined for an attempted zero/nonfinite-capacity request")
    payload = user["req_chunks"] * cfg.chunk_size_bits[user["req_quality"]]
    return cfg.slot_duration_s - (payload / capacity + s.ENCODING_TIME_S + s.DECODING_TIME_S)


def components(region, cfg, s, boundary=None):
    chunk_seconds = cfg.slot_duration_s / cfg.playback_chunks_per_slot
    rates = np.asarray(cfg.chunk_size_bits) / chunk_seconds
    quality = switching = delay = negative = attempts = 0.
    for user in region["users"]:
        d = delay_seconds(user, cfg, s)
        delay += d
        attempts += bool(user["req_chunks"])
        negative += bool(user["req_chunks"] and d < 0)
        if user["delivered"] > 0:
            k, previous = user["req_quality"], user["last_quality_before"]
            quality += PSNR_DB[k] / PSNR_DB[-1]
            if previous >= 0:
                switching += abs(rates[k] - rates[previous])
    move = boundary["relocation_energy_j"] if boundary else 0.
    hire = boundary["hiring_cost_weighted"] if boundary else 0.
    propulsion = move + region["hover_energy_j"]
    out = dict(quality_gain=s.BETA * quality, switch_penalty=s.DELTA * switching,
        delay_penalty=s.PHI * delay, energy_penalty=s.VARSIGMA * propulsion,
        hiring_penalty=hire, signed_delay_seconds=delay, attempted_user_slots=attempts,
        negative_delay_user_slots=negative, propulsion_energy_j=propulsion,
        communication_energy_j=region["communication_energy_j"],
        uav_consumed_j=propulsion + region["communication_energy_j"])
    out["raw_reward"] = out["quality_gain"] - sum(out[k] for k in COMPONENTS[1:])
    out["training"] = out["raw_reward"] * s.REWARD_SCALE
    if not np.isfinite(list(out.values())).all():
        raise ValueError("Nonfinite UAVRTV reward")
    return out
