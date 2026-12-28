"""Each trial its own random stream: a
trial's start, commands and pushes depend on its seed and index only -
not on the policy, another world's fall, the batch size, or which plant
the world runs."""

from __future__ import annotations

import unittest
from pathlib import Path

from trainnr_mjlab.trial_streams import ALL_TRIALS, stream_seed

PROJECT = Path(__file__).resolve().parents[2] / "projects" / "go2-walk"
FIT = "fit@0ad6202797c5"
TICKS = 300
# Below the observation noise a coupled draw would show (see the test).
NOISE_BOUND = 0.1


class TheSeeds(unittest.TestCase):
    def test_a_draw_s_seed_is_its_name_and_nothing_else(self) -> None:
        self.assertEqual(
            stream_seed(1000, 3, "command:twist", 0),
            stream_seed(1000, 3, "command:twist", 0),
        )
        seeds = {
            stream_seed(1000, 3, "command:twist", 0),
            stream_seed(1000, 4, "command:twist", 0),
            stream_seed(1000, 3, "command:twist", 1),
            stream_seed(1000, 3, "reset:reset_base", 0),
            stream_seed(1001, 3, "command:twist", 0),
            stream_seed(1000, ALL_TRIALS, "step:0", 0),
        }
        self.assertEqual(len(seeds), 6)
        self.assertLess(max(seeds), 1 << 63)


def _cuda() -> bool:
    try:
        import torch  # noqa: PLC0415

        return torch.cuda.is_available()
    except ImportError:
        return False


@unittest.skipUnless(
    (PROJECT / "robots" / "go2" / "go2.xml").is_file() and _cuda(),
    "needs the go2-walk project and a GPU",
)
class TheScenario(unittest.TestCase):
    @staticmethod
    def given(schedule: list, end: int) -> list:
        """What a trial was given: its start, commands and pushes."""
        return [
            e
            for e in schedule
            if e[0] < end
            and (e[1] in ("start", "command") or e[1:3] == ["interval", "push_robot"])
        ]

    @staticmethod
    def roll(worlds: int, falling: int = 0, fit: str | None = None) -> list[dict]:
        """`worlds` worlds for TICKS ticks, the first `falling` of them
        driven by large random actions until they fall; per world its
        scenario, the tick its first episode ended, its actor observation
        at every tick, and its build-time physics draws."""
        import torch  # noqa: PLC0415
        import warp as wp  # noqa: PLC0415
        from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv  # noqa: PLC0415

        from trainnr_mjlab.trial_streams import TrialStreams  # noqa: PLC0415
        from trainnr_mjlab.walks import use_project, walk_spec  # noqa: PLC0415

        wp.init()
        use_project(PROJECT)
        spec = walk_spec("go2")
        cfg, _ = spec.env_cfg(dr_span=spec.default_span, pin_scale=None, fit=fit)
        cfg.scene.num_envs = worlds
        cfg.seed = 1000
        env = ManagerBasedRlEnv(cfg, device="cuda:0")
        streams = TrialStreams.install(env, 1000)
        model = env.sim.model
        physics = [
            {
                "geom_friction": model.geom_friction[w].clone().cpu(),
                "body_ipos": model.body_ipos[w].clone().cpu(),
            }
            for w in range(worlds)
        ]
        generator = torch.Generator(device="cuda:0").manual_seed(7)
        ended = [TICKS] * worlds
        seen: list[list] = [[] for _ in range(worlds)]
        for tick in range(TICKS):
            action = torch.zeros(
                worlds, env.action_manager.total_action_dim, device="cuda:0"
            )
            if falling:
                action[:falling] = 3.0 * torch.randn(
                    falling, action.shape[1], device="cuda:0", generator=generator
                )
            obs, _, terminated, _, _ = env.step(action)
            for w in range(worlds):
                seen[w].append(obs["actor"][w].clone().cpu())
            for world in terminated.nonzero().flatten().tolist():
                ended[world] = min(ended[world], tick + 1)
        out = [
            {
                "schedule": streams.schedule(w, TICKS),
                "ended": ended[w],
                "observations": seen[w],
                "physics": physics[w],
            }
            for w in range(worlds)
        ]
        env.close()
        return out

    @classmethod
    def setUpClass(cls) -> None:
        cls.still = cls.roll(6)

    def assert_same(self, a: list[dict], b: list[dict]) -> None:
        for x, y in zip(a, b, strict=False):
            end = min(x["ended"], y["ended"])
            self.assertEqual(
                self.given(x["schedule"], end), self.given(y["schedule"], end)
            )

    def assert_same_physics(self, a: list[dict], b: list[dict], *fields: str) -> None:
        import torch  # noqa: PLC0415

        for x, y in zip(a, b, strict=False):
            for name in fields:
                self.assertTrue(
                    torch.equal(x["physics"][name], y["physics"][name]), name
                )

    def test_a_neighbour_s_fall_leaves_a_standing_world_alone(self) -> None:

        mixed = self.roll(6, falling=3)
        self.assertTrue(any(w["ended"] < TICKS for w in mixed[:3]), "nobody fell")
        self.assert_same(self.still[3:], mixed[3:])
        # Its observations too, noise included (once the noise
        # followed whichever world's event fired last in the tick, and a
        # standing world's observation moved by 2.07 at a neighbour's
        # reset). The GPU's own rounding differs between two identical runs
        # by about 1e-5 and can grow over hundreds of ticks (0.02 measured
        # 2026-10-17); a coupled noise draw would move a joint velocity by
        # up to its 1.5 span at once. The bound sits between the two.
        for x, y in zip(self.still[3:], mixed[3:], strict=True):
            for tick, (a, b) in enumerate(
                zip(x["observations"], y["observations"], strict=True)
            ):
                self.assertLess(float((a - b).abs().max()), NOISE_BOUND, f"tick {tick}")

    def test_the_batch_size_leaves_a_trial_alone(self) -> None:
        small = self.roll(3)
        self.assert_same(self.still[:3], small)
        self.assert_same_physics(self.still[:3], small, "geom_friction", "body_ipos")

    def test_another_plant_gives_the_same_start_commands_and_pushes(self) -> None:
        other = self.roll(6, fit=FIT)
        self.assert_same(self.still, other)
        self.assert_same_physics(self.still, other, "geom_friction", "body_ipos")

    def test_a_configuration_with_draws_the_streams_miss_is_refused(self) -> None:
        from types import SimpleNamespace  # noqa: PLC0415

        from trainnr_mjlab.trial_streams import uncovered_draws  # noqa: PLC0415

        def term() -> None: ...

        cfg = SimpleNamespace(
            func=term, is_global_time=True, min_step_count_between_reset=0
        )
        env = SimpleNamespace(
            event_manager=SimpleNamespace(
                _mode_term_names={"interval": ["push"], "step": ["kick"]},
                _mode_term_cfgs={"interval": [cfg], "step": [cfg]},
            ),
            command_manager=SimpleNamespace(_terms={}),
            observation_manager=SimpleNamespace(_group_obs_term_cfgs={}),
        )
        problems = " ".join(uncovered_draws(env))
        self.assertIn("global timer", problems)
        self.assertIn("mode 'step'", problems)


if __name__ == "__main__":
    unittest.main()
