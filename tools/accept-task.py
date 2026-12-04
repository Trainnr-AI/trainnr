"""Accept or reject a task: the scripted expert must pass its referee on
every paired trial, and the do-nothing floor must pass none.

    cd trainnr && uv run --extra sim python ../tools/accept-task.py kitting
    cd trainnr && uv run --extra sim python ../tools/accept-task.py kitting \\
        --overlay '{"tray_center": [0.0, 0.9]}'   # the tray out of reach -> REJECTED
    cd trainnr && uv run --extra sim python ../tools/accept-task.py \\
        --project ../projects/aloha-kitting --name tray-far   # a declared task

Prints the verdict, the counts, the expert's funnel and every reason;
exits 1 on a rejection so a generator loop can read it. Records go to
`--record` as the same JSONL rows every evaluation writes. With
`--project` and `--name`, the task is the project's declared variant
(its `task.json`, overlay included), the records land beside it and the
verdict is written as `acceptance.json` for the index and the Studio.
"""

import argparse
import ast
import contextlib
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from _lab import bootstrap

bootstrap()

import mujoco  # noqa: E402
from trainnr.envs.gymnasium_env import bundle_source  # noqa: E402
from trainnr.mcp_actions import (  # noqa: E402
    TRAINNR_MJLAB_DIR,
    tracking_train_argv,
    walk_train_argv,
)
from trainnr.mcp_jobs import prepare_uv  # noqa: E402
from trainnr.physics.backend import instrument_stamp  # noqa: E402
from trainnr.project import index_project, write_index  # noqa: E402
from trainnr.project.kinds import (  # noqa: E402
    ACCEPTANCE_FILE,
    ACCEPTANCE_SCHEMA,
)
from trainnr.project.locate import Project  # noqa: E402
from trainnr.project.task_ref import (  # noqa: E402
    TaskReference,
    read_task_reference,
)
from trainnr.tasks.acceptance import accept  # noqa: E402
from trainnr.tasks.experts import expert_for, experts  # noqa: E402
from trainnr.tasks.overlay import build_from_reference, build_variant  # noqa: E402
from trainnr.tasks.tracking import is_tracking  # noqa: E402
from trainnr.tasks.walks import (  # noqa: E402
    bundle_walk_shape_missing,
    is_legged,
    walk_robot,
    walk_shape_sentence,
    write_legged_spec,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    reviewable = sorted(entry.name for entry in experts().values())
    parser.add_argument("task", nargs="?", choices=reviewable)
    parser.add_argument("--project", type=Path, default=None, help="a project root")
    parser.add_argument("--name", default=None, help="a declared task in the project")
    parser.add_argument(
        "--record", type=Path, default=None, help="append the rows here"
    )
    parser.add_argument(
        "--overlay",
        default=None,
        help="a variant: JSON with the spec fields you change "
        "(list_task_families lists them)",
    )
    args = parser.parse_args()
    if args.project is not None or args.name is not None:
        if args.project is None or args.name is None:
            parser.error("--project and --name go together")
        sys.exit(0 if review_declared(args.project, args.name) else 1)
    if args.task is None:
        parser.error("name a task, or a --project and --name")
    overlay = json.loads(args.overlay) if args.overlay else None
    task, spec = build_variant(args.task, overlay)
    expert = expert_for(args.task)

    def run_expert(model: Any, initial: Any) -> Any:
        return expert(model, initial, spec=spec)

    verdict = accept(
        task, run_expert, source=bundle_source(task.bundle_dir), record_to=args.record
    )
    print(verdict, flush=True)
    sys.exit(0 if verdict.accepted else 1)


SMOKE_ENVS = 2
SMOKE_ITERATIONS = 2
SMOKE_AGENT = "smoke"
SMOKE_DONE_MARK = "[smoke] done"  # the trainer's last line (trainnr_mjlab.walk_train)
ACCEPTANCE_LOG = "acceptance.log"
Runner = Callable[..., subprocess.CompletedProcess[Any]]


def review_walk(  # noqa: PLR0913 - the review's inputs and its two seams
    project: Project,
    folder: Path,
    ref: TaskReference,
    robot: str,
    *,
    run: Runner = subprocess.run,
    prepare: Callable[[Sequence[str], Path], None] = prepare_uv,
    shape_missing: Callable[[str], list[str]] = bundle_walk_shape_missing,
) -> bool:
    """A walk's acceptance is learnability: the environment builds from
    the project's robot and a few PPO iterations run — trainnr_mjlab's smoke,
    in its own venv, with the declared span, through the SAME command
    line the train door spawns (launch environment included). The
    identity it prints is the record. First, the robot's shape: a bundle
    without the parts the trainer reads by name (`tasks.walks.WALK_SHAPES`)
    is refused in one sentence, not after a traceback in the log
    (stranger test 2026-10-03)."""
    legged_spec = None
    if is_legged(ref.task_id):
        # the walk's shape is the model's own, checked as its spec resolves
        # (a part the model lacks is refused by name, the field to declare)
        try:
            legged_spec = str(write_legged_spec(folder, ref.spec, ref.stamp))
        except (FileNotFoundError, KeyError, ValueError) as why:
            _write_walk_verdict(
                project, folder, ref, accepted=False,
                gate="the robot's shape, before the learnability smoke",
                reasons=[str(why).strip("'\"")], identity={}, log=None,
            )  # fmt: skip
            print(f"REJECTED: {ref.stamp} — {why}", flush=True)
            return False
    missing = [] if legged_spec else shape_missing(robot)
    if missing:
        reason = walk_shape_sentence(robot, missing)
        _write_walk_verdict(
            project,
            folder,
            ref,
            accepted=False,
            gate="the robot's shape, before the learnability smoke",
            reasons=[reason],
            identity={},
            log=None,
        )
        print(f"REJECTED: {ref.stamp} — {reason}", flush=True)
        return False
    argv = walk_train_argv(
        agent=SMOKE_AGENT,
        robot=robot,
        project=str(project.root),
        envs=SMOKE_ENVS,
        iterations=SMOKE_ITERATIONS,
        dr_span=ref.dr_span if ref.dr_span is not None else 0.0,
        recorder=False,
        legged_spec=legged_spec,
    )
    log_path = folder / ACCEPTANCE_LOG
    # the door's line is `uv run --no-sync`: its environment is made ready
    # here, as the job runner does for a door (a failure is refused by name)
    prepare(argv, TRAINNR_MJLAB_DIR)
    with log_path.open("w") as log:
        result = run(
            argv,
            cwd=TRAINNR_MJLAB_DIR,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    lines = log_path.read_text(errors="replace").splitlines()
    identity: dict = {}
    for line in lines:
        if "identity:" in line:
            with contextlib.suppress(ValueError, SyntaxError):
                identity = ast.literal_eval(line.split("identity:", 1)[1].strip())
    accepted = result.returncode == 0 and any(SMOKE_DONE_MARK in line for line in lines)
    reasons = (
        []
        if accepted
        else [f"the learnability smoke exited {result.returncode}; see acceptance.log"]
    )
    tracking = (
        json.loads(Path(legged_spec).read_text()).get("tracking") or {}
        if legged_spec
        else {}
    )
    _write_walk_verdict(
        project,
        folder,
        ref,
        accepted=accepted,
        gate=(
            f"learnability smoke: {SMOKE_ENVS} environments, "
            f"{SMOKE_ITERATIONS} PPO iterations"
        ),
        reasons=reasons,
        identity=identity,
        log=log_path.name,
        # accepted, and said: standing still would win a tracking term (#146)
        warnings=[tracking["warning"]] if tracking.get("warning") else [],
    )
    return accepted


TRACKING_SMOKE_ENVS = 64
TRACKING_DONE_MARK = "[tracking] done"  # trainnr_mjlab.tracking_train's last line
TRACKING_MOTION = "raw/motion.npz"
VIDEO_COLLECTION = "video"


def tracking_reference_problems(
    project: Project, stamp: str
) -> tuple[Path | None, str, list[str]]:
    """The reference a tracking task names, in the project, and why it
    cannot be tracked: missing, not made from video, or holding no motion
    for mjlab's tracking task."""
    if not stamp:
        return None, stamp, ["the task names no reference"]
    match = [
        a
        for a in index_project(project).artifacts
        if a.kind == "recording"
        and (a.stamp == stamp or a.stamp.split("@", 1)[0] == stamp)
    ]
    if not match:
        return (
            None,
            stamp,
            [f"no recording {stamp!r} in the project: retarget_video makes one"],
        )
    folder = project.root / match[0].path
    problems = []
    if match[0].summary.get("collection") != VIDEO_COLLECTION:
        problems.append(f"{match[0].stamp} was not made from video (retarget_video)")
    if not (folder / TRACKING_MOTION).is_file():
        problems.append(f"{match[0].stamp} holds no {TRACKING_MOTION}")
    return folder, match[0].stamp, problems


def review_tracking(
    project: Project,
    folder: Path,
    ref: TaskReference,
    *,
    run: Runner = subprocess.run,
    prepare: Callable[[Sequence[str], Path], None] = prepare_uv,
) -> bool:
    """A tracking task's acceptance: its reference is a reference (made
    from video, holding the motion mjlab reads), then learnability, a few
    PPO iterations on it through the SAME command line train_tracking
    spawns, as a walk's smoke."""
    stamp = str(ref.spec.get("reference", ""))
    reference, stamp, problems = tracking_reference_problems(project, stamp)
    if problems or reference is None:
        _write_walk_verdict(
            project, folder, ref, accepted=False,
            gate="the reference, before the learnability smoke",
            reasons=problems, identity={}, log=None,
        )  # fmt: skip
        print(f"REJECTED: {ref.stamp} — {'; '.join(problems)}", flush=True)
        return False
    log_path = folder / ACCEPTANCE_LOG
    # the smoke's run folder is thrown away: its identity.json would read
    # as an experiment of the project
    scratch = tempfile.TemporaryDirectory(prefix="trainnr-accept-")
    run_dir = Path(scratch.name) / "run"
    argv = tracking_train_argv(
        reference=str(reference),
        reference_stamp=stamp,
        log_dir=str(run_dir),
        project=str(project.root),
        envs=TRACKING_SMOKE_ENVS,
        iterations=SMOKE_ITERATIONS,
        task_stamp=ref.stamp,
        recorder=False,
    )
    prepare(argv, TRAINNR_MJLAB_DIR)
    with log_path.open("w") as log:
        result = run(
            argv,
            cwd=TRAINNR_MJLAB_DIR,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    scratch.cleanup()
    lines = log_path.read_text(errors="replace").splitlines()
    identity: dict = {}
    for line in lines:
        if "identity:" in line:
            with contextlib.suppress(ValueError, SyntaxError):
                identity = ast.literal_eval(line.split("identity:", 1)[1].strip())
    accepted = result.returncode == 0 and any(
        TRACKING_DONE_MARK in line for line in lines
    )
    _write_walk_verdict(
        project, folder, ref, accepted=accepted,
        gate=(
            f"learnability smoke: {TRACKING_SMOKE_ENVS} worlds, "
            f"{SMOKE_ITERATIONS} PPO iterations on the reference"
        ),
        reasons=[] if accepted else [
            f"the learnability smoke exited {result.returncode}; see acceptance.log"
        ],
        identity=identity, log=log_path.name,
    )  # fmt: skip
    return accepted


def _write_walk_verdict(  # noqa: PLR0913 - the verdict's fields, each named
    project: Project,
    folder: Path,
    ref: TaskReference,
    *,
    accepted: bool,
    gate: str,
    reasons: list[str],
    identity: dict,
    log: str | None,
    warnings: list[str] | None = None,
) -> None:
    """The walk verdict on disk — atomic, like the index, and the index
    rewritten so the Studio sees it the moment the job ends."""
    record = {
        "schema": ACCEPTANCE_SCHEMA,
        "task": ref.stamp,
        "accepted": accepted,
        "gate": gate,
        "reasons": reasons,
        "refusals": [],
        "identity": identity,
        "instrument": identity.get("actuator", "unrecorded"),
        "judged": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "log": log,
    }
    if warnings:
        record["warnings"] = warnings
        for warning in warnings:
            print(f"WARNING: {warning}", flush=True)
    if log is not None:
        word = "ACCEPTED" if accepted else "REJECTED"
        print(f"{word}: {ref.stamp} — {gate}", flush=True)
    staging = folder / (ACCEPTANCE_FILE + ".tmp")
    staging.write_text(json.dumps(record, indent=1) + "\n")
    staging.replace(folder / ACCEPTANCE_FILE)
    write_index(project, index_project(project))


def review_declared(project_root: Path, name: str) -> bool:
    """Review the project's declared task `name`; write its verdict."""
    project = Project(project_root.resolve()).use()
    try:
        ref = read_task_reference(project, name)
    except (FileNotFoundError, ValueError) as why:
        raise SystemExit(str(why)) from why
    robot = walk_robot(ref.task_id)
    if robot is not None:
        return review_walk(project, ref.folder, ref, robot)
    if is_tracking(ref.task_id):
        return review_tracking(project, ref.folder, ref)
    task = build_from_reference({"task_id": ref.task_id, "spec": ref.spec})
    expert = expert_for(ref.task_id)
    spec = task.task_spec
    folder = ref.folder

    def run_expert(model: Any, initial: Any) -> Any:
        return expert(model, initial, spec=spec)

    verdict = accept(
        task,
        run_expert,
        source=bundle_source(task.bundle_dir),
        record_to=folder / "acceptance-records.jsonl",
    )
    print(verdict, flush=True)
    record = {
        "schema": ACCEPTANCE_SCHEMA,
        "task": verdict.task,
        "accepted": verdict.accepted,
        "reasons": list(verdict.reasons),
        "refusals": list(verdict.refusals),
        "expert_successes": verdict.expert_successes,
        "floor_successes": verdict.floor_successes,
        "trials": verdict.trials,
        "funnel": {k: list(v) for k, v in verdict.funnel.items()},
        "milestones": [name for name, _ in task.protocol.milestones],
        "instrument": instrument_stamp("mujoco", mujoco.__version__),
        "judged": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "records": "acceptance-records.jsonl",
    }
    # Atomic, like the index: a reader never sees half a verdict.
    staging = folder / (ACCEPTANCE_FILE + ".tmp")
    staging.write_text(json.dumps(record, indent=1) + "\n")
    staging.replace(folder / ACCEPTANCE_FILE)
    # The verdict is part of the task's record: the index and the Studio
    # see it the moment the job ends.
    write_index(project, index_project(project))
    return verdict.accepted


if __name__ == "__main__":
    main()
