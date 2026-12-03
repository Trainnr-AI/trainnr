"""A walk for any onboarded legged robot (#100), as the trainer builds it:
a declared spec becomes a `LeggedRobot` (every hinge driven unless pinned,
the stand keyframe the default pose, a scene's floor left to the terrain),
and the walk config and its identity follow; microduck stays its own."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

TRAINNR_TESTS = Path(__file__).resolve().parents[2] / "trainnr"


def _biped() -> str:
    """The small biped trainnr's own legged-walk test onboards."""
    return (TRAINNR_TESTS / "tests" / "fixtures" / "biped.xml").read_text()


class TheLeggedRobot(unittest.TestCase):
    def test_a_spec_becomes_the_robot_and_its_walk(self) -> None:
        import mujoco  # noqa: PLC0415
        from trainnr.bundles import locate  # noqa: PLC0415
        from trainnr.tasks.walks import LEGGED_TARGETS  # noqa: PLC0415

        from trainnr_mjlab.legged_walk import (  # noqa: PLC0415
            IDENTIFIED,
            MODEL_DR_BASIS,
            legged_robot,
            legged_walk_env_cfg,
        )

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "biped"
            bundle.mkdir()
            (bundle / "scene.xml").write_text(_biped())
            locate.add_search_root(Path(tmp))  # the trainer finds it by name
            self.addCleanup(locate._SEARCH_ROOTS.remove, Path(tmp))
            spec = {
                "name": "legged-walk@000000000000",
                "robot": "biped@000000000000",
                "model_file": "scene.xml",
                "actuator": "model",
                "stand_keyframe": "stand",
                "trunk": "torso",
                "foot_sites": ["left_foot", "right_foot"],
                "foot_geoms": ["left_foot_collision", "right_foot_collision"],
                "pinned_joints": ["neck.*"],
                "dr_span": 0.1,
            }
            robot = legged_robot(spec)
            self.assertEqual(robot.pinned, ("^neck_yaw$",))
            self.assertNotIn("^neck_yaw$", robot.pose_joints)
            assert robot.init_state is not None
            self.assertAlmostEqual(robot.init_state.pos[2], 0.28)
            self.assertAlmostEqual(robot.init_state.joint_pos["^left_knee$"], -0.4)
            self.assertEqual(robot.pose_std_standing["^left_knee$"], 0.15)
            cfg, identity = legged_walk_env_cfg(robot, law_dr_span=0.0)
            # the targets kept in the joints' ranges in training (#158); a
            # spec without the key (a run trained before it) clips nothing
            clipped = legged_robot({**spec, "targets": LEGGED_TARGETS})
            self.assertEqual(clipped.target_ranges["^left_knee$"], (-2.0, 0.0))
            self.assertNotIn("^neck_yaw$", clipped.target_ranges)  # pinned
            self.assertEqual(robot.target_ranges, {})
            clip_cfg, clip_identity = legged_walk_env_cfg(clipped, law_dr_span=0.0)
            self.assertEqual(
                clip_cfg.actions["joint_pos"].clip, dict(clipped.target_ranges)
            )
            self.assertEqual(clip_identity["targets"], LEGGED_TARGETS)
            self.assertIsNone(cfg.actions["joint_pos"].clip)
            self.assertNotIn("targets", identity)
            spanned, spanned_identity = legged_walk_env_cfg(robot, law_dr_span=0.03)
            with self.assertRaisesRegex(SystemExit, "fitted actuator bundle"):
                legged_walk_env_cfg(robot, law_dr_span=IDENTIFIED)
            spec_fn = cfg.scene.entities["robot"].spec_fn
            planes = [
                g
                for g in spec_fn().worldbody.geoms
                if g.type == mujoco.mjtGeom.mjGEOM_PLANE
            ]
            self.assertEqual(planes, [])  # the scene's floor left to mjlab's terrain
        self.assertEqual(identity["dr_basis"], MODEL_DR_BASIS)
        # dr_span on the model's own actuators is drawn, not dropped (#150)
        self.assertIn(
            "±0.03 around the model's own actuators", spanned_identity["dr_basis"]
        )
        for name in ("model_gains", "model_torque", "model_damping", "model_friction"):
            self.assertNotIn(name, cfg.events)
            params = spanned.events[name].params
            self.assertEqual(params["operation"], "scale")
            span = (
                params.get("ranges")
                or params.get("kp_range")
                or params.get("effort_limit_range")
            )
            self.assertEqual(span, (0.97, 1.03))
        self.assertTrue(identity["actuator"].startswith("biped-model-actuators@"))
        self.assertEqual(identity["head"], "pinned")
        self.assertEqual(
            cfg.actions["joint_pos"].actuator_names, ("^(?!^neck_yaw$).*",)
        )

    def test_the_mirror_draws_the_runs_own_robot(self) -> None:
        """The Studio's Simulator draws a walk by its bundle: for the legged
        walk, the robot its run recorded, never the name `legged`."""
        from trainnr_mjlab.walks import LEGGED, adopt_legged, bundle_of  # noqa: PLC0415

        self.assertEqual(bundle_of("go2"), "go2")
        adopt_legged({"robot": "nano@0123456789ab"})
        self.addCleanup(adopt_legged, None)
        self.assertEqual(bundle_of(LEGGED), "nano")

    def test_a_spec_key_it_does_not_read_is_refused(self) -> None:
        from trainnr_mjlab.legged_walk import legged_robot  # noqa: PLC0415

        with self.assertRaisesRegex(ValueError, "has no colour"):
            legged_robot({"colour": "red"})


if __name__ == "__main__":
    unittest.main()
