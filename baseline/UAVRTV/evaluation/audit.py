"""Independent reward / transmission reconstruction plus unchanged shared physics audit."""
import json
import math
from pathlib import Path
import numpy as np
from baseline.UAVRTV.common import io
from proposed.evaluation.verify import _verify_physics, load_config
from proposed.environment.simulator import uav_link_capacity_bps
from proposed.environment.radio import rsu_link_capacity_bps
from proposed.environment.battery import battery_power_cap_w
from baseline.NDTVS.rewards.qoe import PSNR_DB


def audit(root):
    root = Path(root)
    data = json.loads((root / "resolved_config.json").read_text())
    cfg, reward = load_config(root), data["reward"]
    records = [json.loads(line) for line in (root / "trace.jsonl").read_text().splitlines()]
    errors, boundaries, last_quality = [], {}, {u: -1 for u in range(cfg.num_users)}
    totals = dict(quality_gain=0., switch_penalty=0., delay_penalty=0., energy_penalty=0., hiring_penalty=0.)
    diagnostic = dict(signed_delay_seconds=0., attempted_user_slots=0., negative_delay_user_slots=0.,
                      propulsion_energy_j=0., communication_energy_j=0.)
    episode_ends, ended, slots = 0, False, 0

    def check(ok, message):
        if not ok:
            errors.append(message)

    def close(a, b):
        return np.isclose(a, b, rtol=1e-10, atol=1e-7)

    check(bool(records) and records[0].get("algorithm") == "uavrtv", "Missing UAVRTV start")
    check(reward["version"] == "uavrtv-literal-delay-propulsion-hiring-v2", "Wrong native reward version")
    rates = np.asarray(cfg.chunk_size_bits) * cfg.playback_chunks_per_slot / cfg.slot_duration_s
    fixed_level = (cfg.uav_power_levels - 1) // cfg.uav_capacity
    fixed_power = fixed_level * cfg.uav_max_total_power_w / (cfg.uav_power_levels - 1)
    for record in records:
        event = record["event"]
        if event == "frame_start":
            boundaries = record["regions"]
            for rg in boundaries.values():
                check(rg["executed_hire"] == int(bool(rg["feasible_points"])), "Always-hire invariant")
                ordered = sorted(rg["user_state"], key=lambda u: (u["Q"], u["user"]))
                ids = [u["user"] for u in ordered]
                check(sorted(rg["executed_rsu_users"]) == sorted(ids[:cfg.rsu_capacity]), "RSU low-buffer scheduling")
                expected_uav = ids[cfg.rsu_capacity:cfg.rsu_capacity + cfg.uav_capacity] if rg["executed_hire"] else []
                check(sorted(rg["executed_uav_users"]) == sorted(expected_uav), "UAV residual scheduling")
        elif event == "slot":
            slots += 1
            users = [u for rg in record["regions"].values() for u in rg["users"]]
            check(sorted(u["user"] for u in users) == list(range(cfg.num_users)), "Missing/duplicate user")
            for m, rg in record["regions"].items():
                expected = dict.fromkeys(totals, 0.)
                diag = dict.fromkeys(diagnostic, 0.)
                remaining = cfg.frame_slots - record["slot_in_frame"]
                mean_power = min(fixed_power, battery_power_cap_w(rg["battery_before_j"], remaining, cfg) / cfg.uav_capacity)
                for u in rg["users"]:
                    i, k = u["user"], u["req_quality"]
                    check(last_quality[i] == u["last_quality_before"], "Quality history mismatch")
                    if u["req_chunks"]:
                        capacity = float(u["capacity_bps"])
                        check(capacity > 0 and math.isfinite(capacity), "Undefined native download time")
                        if capacity > 0 and math.isfinite(capacity):
                            delay = cfg.slot_duration_s - (u["req_chunks"] * cfg.chunk_size_bits[k] / capacity
                                + reward["encoding_time_s"] + reward["decoding_time_s"])
                            expected["delay_penalty"] += reward["phi_per_second"] * delay
                            diag["signed_delay_seconds"] += delay
                            diag["attempted_user_slots"] += 1
                            diag["negative_delay_user_slots"] += delay < 0
                    if u["delivered"]:
                        expected["quality_gain"] += reward["beta"] * PSNR_DB[k] / PSNR_DB[-1]
                        if last_quality[i] >= 0:
                            expected["switch_penalty"] += reward["delta_per_bps"] * abs(rates[k] - rates[last_quality[i]])
                        last_quality[i] = k
                    # Independently derive mean-channel requests, without importing transmission.py.
                    cap = int(u["queue_admissible_cap"])
                    if u["provider"] == 1:
                        mean_capacity = rsu_link_capacity_bps(u["rsu_horizontal_distance_m"], 1., cfg)
                        expected_chunks, expected_quality = 0, 0
                        for q in reversed(range(cfg.num_quality_levels)):
                            count = max(0, min(cfg.max_chunks_per_slot, cap,
                                int(math.floor(mean_capacity * cfg.slot_duration_s / cfg.chunk_size_bits[q] + 1e-9))))
                            if count:
                                expected_chunks, expected_quality = count, q
                                break
                        check(u["req_chunks"] == expected_chunks and k == expected_quality, "RSU external transmission rule")
                    elif u["provider"] == 2:
                        latent = record["uavrtv_continuous_actions"][m][1 + i]
                        quality = min(cfg.num_quality_levels - 1, max(0,
                            int(math.floor((latent + 1) * .5 * cfg.num_quality_levels))))
                        mean_capacity = uav_link_capacity_bps(u["uav_horizontal_distance_m"], 1., mean_power, cfg)[0]
                        count = max(0, min(cfg.max_chunks_per_slot, cap,
                            int(math.floor(mean_capacity * cfg.slot_duration_s / cfg.chunk_size_bits[quality] + 1e-9))))
                        check(u["req_chunks"] == count and k == (quality if count else 0), "UAV external chunk / quality rule")
                        check(u["req_power_level"] == (fixed_level if count else 0), "Fixed reserved RF power")
                first = record["slot_in_frame"] == 0
                move = boundaries[m]["relocation_energy_j"] if first else 0.
                diag["propulsion_energy_j"] = move + rg["hover_energy_j"]
                diag["communication_energy_j"] = rg["communication_energy_j"]
                expected["energy_penalty"] = reward["varsigma_per_joule"] * diag["propulsion_energy_j"]
                expected["hiring_penalty"] = reward["lambda_h"] * reward["hiring_cost_per_frame"] * rg["hired"] if first else 0.
                raw = expected["quality_gain"] - sum(expected[k] for k in totals if k != "quality_gain")
                actual = record["rewards"][m]
                for key in totals:
                    check(close(actual[key], expected[key]), key + " arithmetic")
                    totals[key] += expected[key]
                for key in diagnostic:
                    check(close(actual[key], diag[key]), key + " arithmetic")
                    diagnostic[key] += diag[key]
                check(close(actual["raw_reward"], raw), "Raw native reward")
                check(close(actual["training"], raw * reward["scale"]), "Scaled SAC reward")
        elif event == "episode_end":
            episode_ends += 1
            for key, value in totals.items():
                check(close(record[key + "_total"], value), key + " summary")
            for key, value in diagnostic.items():
                check(close(record[key], value), key + " summary")
            check(close(record["energy_consumed_j"], diagnostic["propulsion_energy_j"] + diagnostic["communication_energy_j"]), "Battery vs reward energy scope")
            check(close(record["uavrtv_reward_total"], totals["quality_gain"] - sum(totals[k] for k in totals if k != "quality_gain")), "Total native reward")
        elif event == "baseline_end":
            ended = record.get("status") == "complete"
    check(ended and episode_ends == 1 and slots == cfg.num_frames * cfg.frame_slots, "Incomplete episode")
    passed, failed, details = _verify_physics(root)
    errors.extend(details)
    result = dict(valid=not errors and not failed, physics_checks_passed=sum(passed.values()),
                  physics_checks_failed=dict(failed), errors=errors[:50])
    io.atomic(root / "audit.json", result)
    if not result["valid"]:
        raise ValueError("UAVRTV trace audit failed: " + str(result))
    return result
