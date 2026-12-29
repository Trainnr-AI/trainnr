"""Each trial its own random stream, and its scenario on its row.

mjlab draws every random number from torch's one global stream: the
reset events (start pose, randomized physics), the interval events
(pushes) and their timers, the command resampler, the observation noise.
A world that falls and resets mid-rollout therefore moves every later
draw of every other world, and a world whose events differ (another
plant, a degenerate pinning event) moves them from the start. Two
policies judged "on the same seed" were then not given the same
commands: in one Go2 comparison at two ticks of delay, every pair
differed (measured 2026-10-16).

`TrialStreams.install(env, seed)` re-routes those draws:

- every call of an event term (reset, interval) and of the command
  resampler runs once per world, the global stream seeded from (seed,
  trial, what is drawn, how many times it has been drawn for that trial),
  and the interval timers are redrawn the same way;
- the build-time physics (the startup events of mjlab's randomization
  module: friction, centre of mass, inertia, encoder bias) is redrawn per
  world the same way, so it no longer depends on the batch size;
- the observation noise, drawn across the batch, is seeded from (seed,
  tick) immediately before the step's observations are computed, so it
  does not depend on what any world's events drew earlier in the tick
  (it does depend on the batch size: one draw serves every world).

A trial's start, physics draws, commands and pushes then depend on its
seed and index alone - not on the policy, another world's fall, the batch
size or the plant - and its scenario (the start pose, every command
target, every event by name and tick) is logged on its row so that an
analysis checks the pairing instead of assuming it. Values drawn inside
an event (a push's velocity, a friction draw) come from the trial's own
stream and are logged by name, not by value. Configurations with draws
these streams do not cover are refused by name (`uncovered_draws`).
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

import torch

#: What a protocol records when its trials ran on their own streams; a
#: new value is a new protocol (and a new certificate name).
TRIAL_STREAMS = "per-trial streams 2 (trainnr_mjlab.trial_streams, 2026-10-17)"
#: Decimals a scenario's values keep: enough to tell two schedules apart,
#: few enough that the same draw on two devices hashes alike.
SCENARIO_DECIMALS = 6
#: The trial index a draw shared by every world is filed under.
ALL_TRIALS = -1
#: Modes whose terms run per world (the rest run batched, seeded per call).
PER_WORLD_MODES = ("reset", "interval", "startup")
#: Startup events from this module randomize; the others (a field
#: expansion) draw nothing and are left as the env built them.
RANDOMIZING_MODULE = "mjlab.envs.mdp.dr"


def stream_seed(seed: int, trial: int, name: str, count: int) -> int:
    """The global stream's seed for one draw: a hash, so neighbouring
    trials or counts get unrelated streams."""
    digest = hashlib.sha256(f"{seed}/{trial}/{name}/{count}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def _values(tensor: Any) -> list[float]:
    return [round(float(v), SCENARIO_DECIMALS) for v in tensor.flatten().tolist()]


class _PerWorld:
    """An event term's function, called once per world under that world's
    own stream; the term's other attributes (its `reset`, its recompute
    level) pass through."""

    def __init__(self, func: Any, name: str, mode: str, streams: TrialStreams) -> None:
        self._func = func
        self._name = name
        self._mode = mode
        self._streams = streams

    def __getattr__(self, attribute: str) -> Any:
        # copy and pickle look up dunders before __init__ has run
        if attribute.startswith("__") or attribute == "_func":
            raise AttributeError(attribute)
        return getattr(self._func, attribute)

    def __call__(self, env: Any, env_ids: Any, **params: Any) -> Any:
        streams = self._streams
        if env_ids is None or self._mode not in PER_WORLD_MODES:
            streams.seed(ALL_TRIALS, f"{self._mode}:{self._name}")
            return self._func(env, env_ids, **params)
        for world in env_ids.tolist():
            ids = torch.tensor([world], dtype=torch.int64, device=env_ids.device)
            streams.seed(world, f"{self._mode}:{self._name}")
            self._func(env, ids, **params)
            streams.log(world, [self._mode, self._name])
            if self._mode == "interval":
                streams.redraw_timer(self._name, world)
        return None


class TrialStreams:
    """The per-trial streams of one evaluation env (one world per trial)."""

    def __init__(self, env: Any, seed: int) -> None:
        self.env = env
        self.seed_value = seed
        self.counts: dict[tuple[int, str], int] = defaultdict(int)
        self.tick = 0
        self.scenario: list[list[Any]] = [[] for _ in range(env.num_envs)]

    # -- the streams ---------------------------------------------------

    def seed(self, trial: int, name: str) -> None:
        count = self.counts[(trial, name)]
        self.counts[(trial, name)] = count + 1
        torch.manual_seed(stream_seed(self.seed_value, trial, name, count))

    def log(self, world: int, entry: list[Any]) -> None:
        self.scenario[world].append([self.tick, *entry])

    def redraw_timer(self, name: str, world: int) -> None:
        """An interval event's next firing time, from the world's stream."""
        manager = self.env.event_manager
        index = manager._mode_term_names["interval"].index(name)
        cfg = manager._mode_term_cfgs["interval"][index]
        if cfg.is_global_time:
            return
        lower, upper = cfg.interval_range_s
        self.seed(world, f"timer:{name}")
        draw = float(torch.rand(1)) * (upper - lower) + lower
        manager._interval_term_time_left[index][world] = draw

    # -- installing ----------------------------------------------------

    @classmethod
    def install(cls, env: Any, seed: int) -> TrialStreams:
        """Wrap `env`'s event terms, timers, command resampler and
        observation compute, redraw the build-time physics per world, then
        reset every world under the new streams (the env's own reset at
        construction drew from the shared stream)."""
        uncovered = uncovered_draws(env)
        if uncovered:
            raise ValueError("per-trial streams do not cover: " + "; ".join(uncovered))
        streams = cls(env, seed)
        manager = env.event_manager
        for mode, names in manager._mode_term_names.items():
            for name, cfg in zip(names, manager._mode_term_cfgs[mode], strict=True):
                if not isinstance(cfg.func, _PerWorld):
                    cfg.func = _PerWorld(cfg.func, name, mode, streams)
        streams._wrap_timers()
        streams._wrap_commands()
        streams._wrap_step()
        streams._wrap_observations()
        streams._redraw_startup()
        env.reset()
        streams._log_starts()
        return streams

    def _redraw_startup(self) -> None:
        """The randomizing startup events again, once per world on its own
        stream (mjlab's randomization scales from the stored defaults, so a
        redraw replaces the build-time draw), then the constants they move
        recomputed as mjlab's own apply would."""
        manager = self.env.event_manager
        strongest = None
        for cfg in manager._mode_term_cfgs.get("startup", []):
            func = cfg.func._func if isinstance(cfg.func, _PerWorld) else cfg.func
            if not getattr(func, "__module__", "").startswith(RANDOMIZING_MODULE):
                continue
            worlds = torch.arange(self.env.num_envs, device=self.env.device)
            cfg.func(self.env, worlds, **cfg.params)
            level = getattr(func, "recompute", None)
            if level is not None and (strongest is None or level > strongest):
                strongest = level
        if strongest is not None and int(strongest) > 0:
            self.env.sim.recompute_constants(strongest)

    def _wrap_observations(self) -> None:
        """The step's observations (one compute a tick, noise drawn across
        the batch) under a stream seeded by the tick alone."""
        manager = self.env.observation_manager
        compute = manager.compute

        def seeded(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("env_ids") is None:
                self.seed(ALL_TRIALS, f"observe:{self.tick}")
            else:  # a reset's partial compute, on its own name
                self.seed(ALL_TRIALS, f"observe-reset:{self.tick}")
            return compute(*args, **kwargs)

        manager.compute = seeded

    def _wrap_timers(self) -> None:
        manager = self.env.event_manager
        reset = manager.reset

        def per_world_reset(env_ids: Any = None) -> Any:
            info = reset(env_ids)
            worlds = range(self.env.num_envs) if env_ids is None else env_ids.tolist()
            for name in manager._mode_term_names.get("interval", []):
                for world in worlds:
                    self.redraw_timer(name, world)
            return info

        manager.reset = per_world_reset

    def _wrap_commands(self) -> None:
        for name, term in self.env.command_manager._terms.items():
            resample = term._resample

            def per_world(
                env_ids: Any,
                term: Any = term,
                name: str = name,
                resample: Any = resample,
            ) -> None:
                for world in env_ids.tolist():
                    ids = torch.tensor(
                        [world], dtype=torch.int64, device=env_ids.device
                    )
                    self.seed(world, f"command:{name}")
                    resample(ids)
                    self.log(
                        world, ["command", name, *self._command_target(term, world)]
                    )

            term._resample = per_world

    @staticmethod
    def _command_target(term: Any, world: int) -> list[float]:
        """What a command term was told to track, before a heading or world
        frame turns it into this tick's body twist: the drawn twist, the
        heading target and the mode flags."""
        values = _values(term.vel_command_b[world])
        for field in (
            "heading_target",
            "is_heading_env",
            "is_standing_env",
            "is_world_env",
            "is_forward_env",
        ):
            if hasattr(term, field):
                values.append(
                    round(float(getattr(term, field)[world]), SCENARIO_DECIMALS)
                )
        return values

    def _wrap_step(self) -> None:
        step = self.env.step

        def seeded_step(action: Any) -> Any:
            self.seed(ALL_TRIALS, f"step:{self.tick}")
            self.tick += 1
            return step(action)

        self.env.step = seeded_step

    def _log_starts(self) -> None:
        """Each world's start, after the reset under its own stream."""
        robot = self.env.scene["robot"].data
        # relative to the world's slot on the grid, which moves with the
        # batch size; the draw is the offset from it and the orientation
        origins = self.env.scene.env_origins
        for world in range(self.env.num_envs):
            pose = robot.root_link_pose_w[world]
            self.scenario[world].insert(
                0,
                [
                    0,
                    "start",
                    *_values(pose[:3] - origins[world]),
                    *_values(pose[3:]),
                    *_values(robot.joint_pos[world]),
                ],
            )

    # -- reading -------------------------------------------------------

    def schedule(self, world: int, until_tick: int) -> list[list[Any]]:
        """A trial's scenario up to the tick its episode ended."""
        return [entry for entry in self.scenario[world] if entry[0] < until_tick]

    def digest(self, world: int, until_tick: int) -> str:
        text = json.dumps(self.schedule(world, until_tick), separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def uncovered_draws(env: Any) -> list[str]:
    """What in `env` draws random numbers outside the per-trial streams:
    event modes and options the wrapper does not route per world, command
    terms that draw outside their resampler, noise models with state."""
    import inspect  # noqa: PLC0415

    problems = []
    manager = env.event_manager
    for mode, names in manager._mode_term_names.items():
        cfgs = manager._mode_term_cfgs[mode]
        for name, cfg in zip(names, cfgs, strict=True):
            func = cfg.func._func if isinstance(cfg.func, _PerWorld) else cfg.func
            if mode not in PER_WORLD_MODES:
                problems.append(f"event {name!r} runs in mode {mode!r}")
            if mode == "interval" and cfg.is_global_time:
                problems.append(f"event {name!r} fires on a global timer")
            if getattr(cfg, "min_step_count_between_reset", 0):
                problems.append(f"event {name!r} skips resets by step count")
            if not inspect.isfunction(func):
                problems.append(f"event {name!r} is a class term with its own state")
    for name, term in env.command_manager._terms.items():
        if getattr(term.cfg, "init_velocity_prob", 0.0):
            problems.append(f"command {name!r} draws a start velocity at reset")
    for group, terms in env.observation_manager._group_obs_term_cfgs.items():
        for term in terms:
            noise = getattr(term, "noise", None)
            if noise is not None and type(noise).__name__ == "NoiseModelCfg":
                problems.append(f"observation {group!r} has a stateful noise model")
    return problems
