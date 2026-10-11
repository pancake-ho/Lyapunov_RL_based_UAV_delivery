"""CPU physics/reward tests without PyTorch; profiles are not learned results."""
import ast
import contextlib
import io
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
from baseline.UAVRTV.common import imports
from config_hppo import HPPOConfig
from baseline.UAVRTV.common.settings import load, validate
from baseline.UAVRTV.common.scenario import PairingObserver
from baseline.UAVRTV.environment.shared import SharedUAVRTVEnv
from baseline.UAVRTV.rewards.paper import components, delay_seconds
from baseline.UAVRTV.training.rollout import run_episode
from baseline.UAVRTV.evaluation.audit import audit
from baseline.UAVRTV import submit
from hppo.env import P3HierarchicalEnv
from env.p3.types import RegionAction


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="uavrtv_native_test_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.s = load()
        self.s.DEVICE = "cpu"
        self.cfg = replace(HPPOConfig(), device="cpu", num_regions=2, users_per_region=5,
                           num_frames=2, frame_slots=3, rsu_capacity=3, uav_capacity=2)

    def test_literal_signed_delay_whole_batch_and_propulsion(self):
        users = [dict(user=0, delivered=3, req_chunks=3, req_quality=3,
                      last_quality_before=0, capacity_bps=24e6),
                 dict(user=1, delivered=0, req_chunks=1, req_quality=3,
                      last_quality_before=2, capacity_bps=2e6)]
        rg = dict(users=users, hover_energy_j=597., communication_energy_j=3.)
        result = components(rg, self.cfg, self.s,
                            dict(relocation_energy_j=10000., hiring_cost_weighted=5.))
        # Whole 12 Mbit successful batch takes .5s; failed 4 Mbit attempt takes 2s.
        self.assertEqual(result["signed_delay_seconds"], -.5)
        self.assertEqual(result["delay_penalty"], -5.)
        self.assertEqual(result["quality_gain"], 1.)
        self.assertEqual(result["switch_penalty"], 3.5)
        self.assertAlmostEqual(result["energy_penalty"], 105.97)
        self.assertAlmostEqual(result["raw_reward"], -108.47)
        self.assertEqual(result["uav_consumed_j"], 10600.)
        self.assertEqual(result["negative_delay_user_slots"], 1)
        # Literal printed sign rewards longer download times. Do not silently rectify it.
        slow = dict(users[1], capacity_bps=1e6)
        self.assertLess(delay_seconds(slow, self.cfg, self.s), delay_seconds(users[1], self.cfg, self.s))
        self.s.ENCODING_TIME_S, self.s.DECODING_TIME_S = .1, .2
        self.assertAlmostEqual(delay_seconds(users[0], self.cfg, self.s), .2)
        self.assertEqual(delay_seconds(dict(req_chunks=0, capacity_bps=0.), self.cfg, self.s), 0.)
        with self.assertRaises(ValueError):
            delay_seconds(dict(users[0], capacity_bps=0.), self.cfg, self.s)

    def test_external_rules_hidden_csi_and_atomic_delivery(self):
        env = SharedUAVRTVEnv(self.cfg)
        env.reset(0)
        env.prepare_frame()
        self.assertEqual(env.act_dim, 1 + self.cfg.num_users)
        actions = {m: np.full(env.act_dim, -1., np.float32) for m in env.regions}
        frame = env.start_from_sac(actions)
        before = {m: (env.observation(m, False), env.requests(m, actions[m])) for m in env.regions}
        self.assertTrue(all(rg["executed_hire"] for rg in frame["regions"].values()))
        fixed_level = (self.cfg.uav_power_levels - 1) // self.cfg.uav_capacity
        for m in env.regions:
            for u in env.region_actions[m].uav_users:
                req = before[m][1]
                if req[u]:
                    self.assertEqual(req[2 * env.N + u], fixed_level)
                    self.assertEqual(req[env.N + u], 0)
        env.trace.rsu_fading[:] = 1e-30
        env.trace.uav_fading[:] = 1e-30
        for m in env.regions:
            obs, mask = env.observation(m, False)
            np.testing.assert_array_equal(obs, before[m][0][0])
            np.testing.assert_array_equal(mask, before[m][0][1])
            np.testing.assert_array_equal(env.requests(m, actions[m]), before[m][1])
        step = env.step_slot({m: env.requests(m, actions[m]) for m in env.regions})
        self.assertTrue(any(u["req_chunks"] > 0 for rg in step.info["regions"].values() for u in rg["users"]))
        self.assertTrue(all(u["delivered"] == 0 for rg in step.info["regions"].values() for u in rg["users"]))

    def test_feasibility_overrides_always_hire(self):
        cfg = replace(self.cfg, initial_battery_j=self.cfg.reserve_battery_j +
                      self.cfg.frame_slots * self.cfg.hover_energy_per_slot_j - 1.)
        env = SharedUAVRTVEnv(cfg)
        env.reset(0)
        env.prepare_frame()
        info = env.start_from_sac({m: np.ones(env.act_dim, np.float32) for m in env.regions})
        self.assertTrue(all(not rg["executed_hire"] for rg in info["regions"].values()))
        constrained = replace(self.cfg, initial_battery_j=self.cfg.reserve_battery_j +
                              self.cfg.frame_slots * self.cfg.hover_energy_per_slot_j + 3.)
        row = run_episode(constrained, self.s, None, 47, self.root / "battery", trace=True,
                          profile="quality_low", rng=np.random.default_rng(2))
        self.assertEqual(row["reserve_violations"], 0)
        self.assertEqual(row["power_violations"], 0)
        self.assertTrue(audit(self.root / "battery")["valid"])

    def test_full_trace_reward_cost_and_tamper_detection(self):
        for i, profile in enumerate(("quality_low", "quality_high", "random")):
            p = self.root / profile
            row = run_episode(self.cfg, self.s, None, 47, p, trace=True,
                              profile=profile, rng=np.random.default_rng(7 + i))
            self.assertTrue(audit(p)["valid"])
            self.assertEqual(row["hired_uav_frames"], self.cfg.num_regions * self.cfg.num_frames)
            self.assertEqual(row["hiring_cost_total"], 20.)  # 4 frames at cost 5, consecutive included.
            self.assertEqual(row["hiring_penalty_total"], row["hiring_cost_total"])
            self.assertAlmostEqual(row["energy_penalty_total"], self.s.VARSIGMA * row["propulsion_energy_j"])
            self.assertAlmostEqual(row["energy_consumed_j"], row["propulsion_energy_j"] + row["communication_energy_j"])
            self.assertEqual(row["q_gt_qe_rate"], 0.)
        p = self.root / "quality_low/trace.jsonl"
        events = [json.loads(line) for line in p.read_text().splitlines()]
        next(e for e in events if e["event"] == "slot")["rewards"]["0"]["delay_penalty"] += 1.
        p.write_text("\n".join(json.dumps(e) for e in events) + "\n")
        with self.assertRaises(ValueError):
            audit(p.parent)

    def test_pairing_with_common_environment_and_snr(self):
        # The observer class is identical to NDTVS, without its Torch analysis imports.
        nd = Path(__file__).resolve().parents[2] / "NDTVS/evaluation/scenario.py"
        ours = Path(__file__).resolve().parents[1] / "common/scenario.py"
        def observer(path):
            return ast.dump(next(n for n in ast.parse(path.read_text()).body
                                 if isinstance(n, ast.ClassDef) and n.name == "PairingObserver"))
        self.assertEqual(observer(nd), observer(ours))
        ObservedShared = type("ObservedShared", (PairingObserver, P3HierarchicalEnv), {})
        common = ObservedShared(self.cfg)
        common.reset(47)
        for _ in range(self.cfg.num_frames):
            common.prepare_frame()
            common.begin_frame({m: np.zeros(self.cfg.num_users, np.int64) for m in common.regions},
                {m: RegionAction(m, 0, -1, (), ()) for m in common.regions})
            for _ in range(self.cfg.frame_slots):
                common.step_slot({m: np.zeros(3 * self.cfg.num_users, np.int64) for m in common.regions})
        fingerprint = common.episode_summary()["scenario_sha256"]
        for offset in (-10, 0, 10):
            cfg = replace(self.cfg, noise_psd_w_hz=self.cfg.noise_psd_w_hz * 10. ** (-offset / 10))
            p = self.root / f"snr{offset}"
            row = run_episode(cfg, self.s, None, 47, p, trace=True,
                              profile="quality_low", rng=np.random.default_rng(5))
            self.assertEqual(row["scenario_sha256"], fingerprint)
            self.assertTrue(audit(p)["valid"])

    def test_settings_submission_and_python310(self):
        validate(self.s)
        self.s.AUTO_ALPHA = True
        with self.assertRaises(ValueError):
            validate(self.s)
        self.s.AUTO_ALPHA = False
        root = Path(__file__).resolve().parents[1]
        for path in root.rglob("*.py"):
            ast.parse(path.read_text(), feature_version=(3, 10))
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            self.assertEqual(submit.main(["--mode", "train", "--dry-run"]), 0)
        self.assertIn("uavrtv-paper-sac", stream.getvalue())
        self.assertNotIn("export ", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
