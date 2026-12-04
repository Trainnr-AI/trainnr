"""A legged walk on zero or narrow command ranges (#157, #161): only the
declared commands are drawn, and the viser viewer's joystick builds for a
range that tops out below its 0.1 floor."""

from __future__ import annotations

import contextlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

TRAINNR_TESTS = Path(__file__).resolve().parents[2] / "trainnr"
SPEC = {
    "name": "legged-walk@000000000000",
    "robot": "biped@000000000000",
    "model_file": "scene.xml",
    "actuator": "model",
    "stand_keyframe": "stand",
    "trunk": "torso",
    "foot_sites": ["left_foot", "right_foot"],
    "foot_geoms": ["left_foot_collision", "right_foot_collision"],
    "pinned_joints": ["neck.*"],
    "dr_span": 0.0,
}


class OnlyTheDeclaredCommands(unittest.TestCase):
    def test_forward_and_standing_worlds_follow_the_ranges(self) -> None:
        from trainnr.bundles import locate  # noqa: PLC0415

        from trainnr_mjlab.legged_walk import (  # noqa: PLC0415
            COMMANDS_DECLARED_ONLY,
            legged_robot,
            legged_walk_env_cfg,
        )

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "biped"
            bundle.mkdir()
            (bundle / "scene.xml").write_text(
                (TRAINNR_TESTS / "tests" / "fixtures" / "biped.xml").read_text()
            )
            locate.add_search_root(Path(tmp))
            self.addCleanup(locate._SEARCH_ROOTS.remove, Path(tmp))

            def twist(command: dict | None) -> tuple[Any, dict]:
                spec = {**SPEC, **({"command": command} if command else {})}
                cfg, identity = legged_walk_env_cfg(legged_robot(spec))
                return cfg.commands["twist"], identity

            standing, identity = twist(
                {"lin_vel_x": [0, 0], "lin_vel_y": [0, 0], "ang_vel_z": [0, 0]}
            )
            forward, _ = twist({"lin_vel_x": [0.05, 0.2], "lin_vel_y": [0, 0]})
            microducks, plain = twist(None)
        self.assertEqual(standing.rel_forward_envs, 0.0)  # no 0.3 m/s worlds
        self.assertGreater(standing.rel_standing_envs, 0.0)  # zero is in range
        self.assertEqual(identity["commands"], COMMANDS_DECLARED_ONLY)
        self.assertEqual(forward.rel_forward_envs, 0.0)
        self.assertEqual(forward.rel_standing_envs, 0.0)  # 0 is outside [0.05, 0.2]
        self.assertGreater(microducks.rel_forward_envs, 0.0)  # microduck's recipe
        self.assertNotIn("commands", plain)


class _Slider:
    def __init__(self, initial_value: float, min: float, max: float, **_: Any) -> None:
        if not min <= initial_value <= max:  # what viser refuses (#161)
            raise ValueError(
                f"add_slider: initial_value ({initial_value}) is outside of "
                f"[min, max] = [{min}, {max}]."
            )
        self.value = initial_value

    def on_update(self, fn: Any) -> Any:
        return fn

    on_click = on_update


class _Gui:
    def add_folder(self, _name: str) -> Any:
        return contextlib.nullcontext()

    def add_checkbox(self, _name: str, initial_value: bool) -> Any:
        return SimpleNamespace(value=initial_value)

    def add_slider(self, _name: str, **kwargs: Any) -> _Slider:
        return _Slider(**kwargs)

    def add_button(self, _name: str, **_: Any) -> _Slider:
        return _Slider(0.0, 0.0, 0.0)


class TheJoystick(unittest.TestCase):
    def test_a_range_below_the_sliders_floor_still_builds(self) -> None:
        import functools  # noqa: PLC0415

        from mjlab.tasks.velocity.mdp.velocity_command import (  # noqa: PLC0415
            UniformVelocityCommand,
            UniformVelocityCommandCfg,
        )

        from trainnr_mjlab.walk_play import command_sliders_that_fit  # noqa: PLC0415

        ranges = UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.05, 0.2), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
        )
        term = SimpleNamespace(cfg=SimpleNamespace(ranges=ranges))
        term.create_gui = functools.partial(UniformVelocityCommand.create_gui, term)
        server = SimpleNamespace(gui=_Gui())
        with self.assertRaisesRegex(ValueError, "outside of"):  # mjlab's own panel
            term.create_gui("twist", server, lambda: 0)
        env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: term))
        command_sliders_that_fit(env)
        term.create_gui("twist", server, lambda: 0)
        self.assertIs(term.cfg.ranges, ranges)  # the commands' own ranges kept
        self.assertEqual(len(term._joystick_sliders), 3)


if __name__ == "__main__":
    unittest.main()
