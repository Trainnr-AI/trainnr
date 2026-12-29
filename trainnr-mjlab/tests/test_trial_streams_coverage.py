"""Every walk trainnr ships runs on per-trial streams: `evaluate_walk`
installs them by default, so a walk with a draw they do not cover would be
refused. Each is built small, wrapped, and stepped once."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from tests.test_zero_commands import SPEC, TRAINNR_TESTS

WORLDS = 3
# The walk's angular-momentum reward reads this sensor; the fixture has none.
ANGMOM = '<subtreeangmom name="root_angmom" body="torso"/>'


def _cuda() -> bool:
    try:
        import torch  # noqa: PLC0415

        return torch.cuda.is_available()
    except ImportError:
        return False


def scenarios(cfg: Any) -> list[str]:
    """Build `cfg` with WORLDS worlds on per-trial streams, one step, and
    each world's scenario digest."""
    import torch  # noqa: PLC0415
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv  # noqa: PLC0415

    from trainnr_mjlab.trial_streams import TrialStreams  # noqa: PLC0415

    cfg.scene.num_envs = WORLDS
    cfg.seed = 1000
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        streams = TrialStreams.install(env, 1000)
        env.step(
            torch.zeros(WORLDS, env.action_manager.total_action_dim, device="cuda:0")
        )
        return [streams.digest(world, 1) for world in range(WORLDS)]
    finally:
        env.close()


@unittest.skipUnless(_cuda(), "needs a GPU")
class EveryWalkIsCovered(unittest.TestCase):
    def assert_streams(self, build: Any) -> None:
        first, again = scenarios(build()), scenarios(build())
        self.assertEqual(first, again)  # the seed and the index alone
        self.assertEqual(len(set(first)), WORLDS)  # each trial its own

    def test_the_microduck_walk(self) -> None:
        from trainnr_mjlab.walks import walk_spec  # noqa: PLC0415

        spec = walk_spec("microduck")
        self.assert_streams(
            lambda: spec.env_cfg(dr_span=spec.default_span, pin_scale=None)[0]
        )

    def test_the_go1_walk(self) -> None:
        from trainnr_mjlab.walks import walk_spec  # noqa: PLC0415

        spec = walk_spec("go1")
        self.assert_streams(
            lambda: spec.env_cfg(dr_span=spec.default_span, pin_scale=None)[0]
        )

    def test_a_declared_legged_walk(self) -> None:
        from trainnr.bundles import locate  # noqa: PLC0415

        from trainnr_mjlab.legged_walk import (  # noqa: PLC0415
            legged_robot,
            legged_walk_env_cfg,
        )

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "biped"
            bundle.mkdir()
            (bundle / "scene.xml").write_text(
                (TRAINNR_TESTS / "tests" / "fixtures" / "biped.xml")
                .read_text()
                .replace("</sensor>", f"{ANGMOM}</sensor>")
            )
            locate.add_search_root(Path(tmp))
            self.addCleanup(locate._SEARCH_ROOTS.remove, Path(tmp))
            for span in (0.0, 0.1):
                spec = {**SPEC, "dr_span": span}
                self.assert_streams(
                    lambda spec=spec, span=span: legged_walk_env_cfg(
                        legged_robot(spec), law_dr_span=span
                    )[0]
                )


if __name__ == "__main__":
    unittest.main()
