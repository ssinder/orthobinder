"""Command-line interface.

One rule shapes this interface: **nothing that spends GPU time runs by
default**. `design` and `rescore` print the exact commands they would run and
exit; the user re-runs with `--execute`. A pipeline that can quietly start a
five-hour job on a shared cluster is a pipeline that will eventually do it by
accident.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from orthobinder import __version__


def _lazy(module: str, name: str):
    """Import an optional part of the package only when it is needed."""
    import importlib

    try:
        return getattr(importlib.import_module(module), name)
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise SystemExit(f"this command needs an optional dependency: {exc}") from exc


def cmd_init(args: argparse.Namespace) -> int:
    from orthobinder.run import Run, RunConfig, parse_hotspots

    config = RunConfig(
        name=args.name,
        target_pdb=str(Path(args.target).resolve()),
        target_chains=[c.strip() for c in args.chains.split(",") if c.strip()],
        binder_chains=[c.strip() for c in args.binder_chains.split(",") if c.strip()],
        binder_lengths=[int(x) for x in args.lengths.split(",") if x.strip()],
        hotspots=parse_hotspots(args.hotspots),
        variants=[v.strip() for v in (args.variants or "").split(",") if v.strip()],
        target_ph=args.ph,
        generators=[e.strip() for e in (args.generators or "").split(",") if e.strip()],
        rescorers=[e.strip() for e in (args.rescorers or "").split(",") if e.strip()],
        seeds=[int(x) for x in args.seeds.split(",") if x.strip()],
        notes=args.notes or "",
    )
    run = Run.create(args.run_dir, config)
    print(f"created run {config.name} at {run.root}")
    print(f"  target chains : {config.target_chains}")
    print(f"  binder chains : {config.binder_chains}")
    print(f"  hotspots      : {[str(h) for h in config.hotspots] or 'none'}")
    print(f"  lengths       : {config.binder_lengths}")
    return 0


def cmd_prep(args: argparse.Namespace) -> int:
    from orthobinder.pipeline.prep import prepare
    from orthobinder.run import Run

    run = Run.open(args.run_dir)
    result = prepare(run)
    print(f"cleaned target -> {result.target_pdb}")
    print(f"  chains        : {result.chains}")
    print(f"  residues      : {result.n_residues}")
    for chain, (lo, hi) in result.chain_ranges.items():
        print(f"  chain {chain}      : {lo}-{hi}  ({len(result.sequences[chain])} aa)")
    for warning in result.warnings:
        print(f"  ! {warning}")
    return 0


def cmd_engines(args: argparse.Namespace) -> int:
    from orthobinder.engines import registry

    print("engines this package can drive:")
    for spec in registry.list_engines():
        caps = spec.capabilities
        flags = [
            name
            for name, on in (
                ("backbone", caps.yields_backbone),
                ("sequence", caps.yields_sequence),
                ("multichain-target", caps.supports_multichain_target),
                ("target-msa", caps.needs_msa),
            )
            if on
        ]
        print(f"  {spec.name:<18} {spec.role:<10} {', '.join(flags) or '-'}")
        if spec.upstream_url:
            print(f"      {spec.upstream_url}")
    print()
    print("known but documented as unsupported on a glibc 2.17 host:")
    for name, reason in sorted(registry.UNSUPPORTED_ENGINES.items()):
        print(f"  {name:<18} {reason}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    doctor = _lazy("orthobinder.compat.doctor", "doctor")
    render = _lazy("orthobinder.compat.doctor", "render_report")
    print(render(doctor()))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    from orthobinder.core.table import DesignsTable, Provenance, columns_by
    from orthobinder.run import Run

    run = Run.open(args.run_dir)
    if not run.designs_table.exists():
        print("no designs table yet; run `orthobinder collect` first")
        return 0
    table = DesignsTable.from_csv(run.designs_table)
    print(f"{len(table)} designs in {run.designs_table}")
    present = set(table.column_names())
    for label, provenance in (
        ("generator (self-reported)", Provenance.GENERATOR),
        ("rescorer (independent)", Provenance.RESCORER),
        ("geometry (model-free)", Provenance.GEOMETRY),
    ):
        have = [c for c in columns_by(provenance) if c in present]
        print(f"  {label}: {len(have)} column(s)")
    from orthobinder.pipeline.rank import has_independent_evidence

    if not has_independent_evidence(table):
        print("  ! no independent rescoring yet: every number here is the")
        print("    generator grading its own homework")
    return 0



def cmd_score(args: argparse.Namespace) -> int:
    from orthobinder.pipeline.score import score_run
    from orthobinder.run import Run

    run = Run.open(args.run_dir)
    result = score_run(run, hotspot_cutoff=args.hotspot_cutoff, limit=args.limit)
    result.table.to_csv(run.designs_table)
    print(f"scored {result.n_scored} design(s) -> {run.designs_table}")
    if result.n_missing:
        print(f"  {result.n_missing} structure(s) could not be scored")
    if result.n_backbone_only:
        print(f"  {result.n_backbone_only} backbone-only design(s) flagged")
    if result.n_remapped:
        print(f"  {result.n_remapped} design(s) needed hotspot renumbering")
    for warning in result.warnings:
        print(f"  ! {warning}")
    return 0


def cmd_rank(args: argparse.Namespace) -> int:
    from orthobinder.core.table import DesignsTable
    from orthobinder.pipeline.rank import RankingPolicy, rank
    from orthobinder.run import Run

    run = Run.open(args.run_dir)
    table = DesignsTable.from_csv(run.designs_table)
    policy = RankingPolicy.from_dict(run.config.ranking)
    # Command-line flags override whatever the run file says.
    for name in (
        "top",
        "identity",
        "fold_rmsd",
        "min_ipsae",
        "ph_mode",
        "ph_target",
    ):
        value = getattr(args, name, None)
        if value is not None:
            setattr(policy, name, value)
    if args.allow_self_reported:
        policy.allow_self_reported = True
        policy.require_independent = False
    for problem in policy.validate():
        print(f"  ! {problem}")
    ranked = rank(table, policy, base_dir=run.root)
    out = run.tables_dir / "ranked.csv"
    ranked.to_csv(out)
    print(f"ranked {len(table)} design(s) -> {out} (top {len(ranked)})")
    for row in ranked.rows[: min(10, len(ranked))]:
        print(f"  {row.get('Rank')}: {row.get('Design')}  score={row.get('composite_score')}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from orthobinder.core.table import DesignsTable
    from orthobinder.pipeline.export import export
    from orthobinder.pipeline.rank import RankingPolicy
    from orthobinder.run import Run

    run = Run.open(args.run_dir)
    ranked_path = run.tables_dir / "ranked.csv"
    if not ranked_path.exists():
        print("no ranked table; run `orthobinder rank` first")
        return 1
    ranked = DesignsTable.from_csv(ranked_path)
    policy = RankingPolicy.from_dict(run.config.ranking)
    result = export(run, ranked, policy, out_dir=args.out)
    print(f"wrote {result.ranked_csv}")
    if result.fasta:
        print(f"wrote {result.fasta}")
    print(f"wrote {len(result.structures)} structure(s)")
    print(f"wrote {result.config_json}")
    for warning in result.warnings:
        print(f"  ! {warning}")
    return 0


def _gpus(args: argparse.Namespace, execute: bool) -> list[str]:
    """Which GPUs to plan for. Detection is read-only; an override wins."""
    from orthobinder.scheduler.gpus import NvidiaSmiNotFound, detect_free_gpus

    override = [g.strip() for g in (getattr(args, "gpus", None) or "").split(",") if g.strip()] or None
    try:
        return detect_free_gpus(override=override)
    except NvidiaSmiNotFound as exc:
        if execute:
            raise SystemExit(
                "no GPU visible and no --gpus given; cannot execute. "
                "Pass --gpus explicitly or run on a machine with nvidia-smi."
            ) from exc
        print("  ! no GPU visible; planning without GPU assignment")
        return []


def _slurm_options(args: argparse.Namespace, run):
    """SLURM options: run.yaml first, then command-line overrides."""
    from orthobinder.scheduler.slurm import SlurmOptions

    data = dict(run.config.slurm or {})
    for flag, key in (
        ("slurm_partition", "partition"),
        ("slurm_time", "time"),
        ("slurm_mem", "mem"),
    ):
        value = getattr(args, flag, None)
        if value:
            data[key] = value
    for flag, key in (
        ("slurm_gpus", "gpus_per_job"),
        ("slurm_cpus", "cpus_per_task"),
        ("slurm_nice", "nice"),
    ):
        value = getattr(args, flag, None)
        if value is not None:
            data[key] = value
    return SlurmOptions.from_dict(data)


def _run_jobs(run, jobs, execute: bool, backend: str = "local", args=None) -> int:
    """Print the plan, and run or submit it only when asked to."""
    from orthobinder.scheduler.queue import JobQueue

    for job in jobs:
        print(job.describe())
        print()

    if backend == "slurm":
        from orthobinder.scheduler.slurm import submit

        options = _slurm_options(args, run)
        submissions = submit(jobs, options, workdir=run.root, dry_run=not execute)
        if not execute:
            print(f"wrote {len(submissions)} batch script(s) under {run.root / 'slurm'}; ")
            print("nothing was submitted. Re-run with --execute to submit them.")
            return 0
        for submission in submissions:
            print(f"submitted {submission.job.name or submission.job.shard} -> {submission.job_id}")
            print(f"  script: {submission.script}")
        return 0

    if not execute:
        print(f"planned {len(jobs)} job(s); nothing was started.")
        print("Re-run with --execute to run them.")
        return 0
    queue = JobQueue(workdir=run.root, logs_dir=run.logs_dir, gpus=[j.gpu for j in jobs if j.gpu])
    outcomes = queue.run(jobs)
    failed = [o for o in outcomes if not o.ok]
    print(f"ran {len(outcomes)} job(s); {len(failed)} failed")
    for outcome in failed:
        print(f"  ! {outcome.job.name or outcome.job.shard}: {outcome.error or outcome.returncode}")
    return 1 if failed and len(failed) == len(outcomes) else 0


def cmd_design(args: argparse.Namespace) -> int:
    from orthobinder.engines import registry
    from orthobinder.pipeline.design import plan_design
    from orthobinder.pipeline.jobs import save_jobs
    from orthobinder.run import Run

    run = Run.open(args.run_dir)
    canonical = registry.ALIASES.get(args.engine, args.engine)
    # On SLURM the allocation owns the devices, so the plan must not pin cards.
    gpus = [] if args.backend == "slurm" else _gpus(args, args.execute)
    extra = {}
    for item in getattr(args, "set", None) or []:
        if "=" not in item:
            print(f"  ! expected key=value, got {item!r}")
            return 2
        key, raw = item.split("=", 1)
        try:
            extra[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            extra[key.strip()] = raw
    jobs = plan_design(run, args.engine, num_designs=args.num_designs, gpus=gpus, extra=extra)
    path = save_jobs(run.engine_dir(canonical), jobs)
    print(f"planned {len(jobs)} job(s) for {canonical} -> {path}")
    return _run_jobs(run, jobs, args.execute, backend=args.backend, args=args)


def cmd_sequence(args: argparse.Namespace) -> int:
    """Design sequences for backbones from a backbone-only engine."""
    import glob as globlib

    from orthobinder.engines import registry
    from orthobinder.pipeline.design import plan_sequencing
    from orthobinder.pipeline.jobs import save_jobs
    from orthobinder.run import Run

    run = Run.open(args.run_dir)
    canonical = registry.ALIASES.get(args.engine, args.engine)
    backbones: list[Path] = []
    for pattern in args.backbones:
        candidate = Path(pattern)
        if candidate.is_dir():
            backbones.extend(sorted(candidate.rglob("*.pdb")))
        elif any(ch in pattern for ch in "*?["):
            backbones.extend(Path(p) for p in sorted(globlib.glob(pattern)))
        else:
            backbones.append(candidate)
    # Trajectory files are intermediate output, not designs.
    backbones = [b for b in backbones if "traj" not in b.name]
    if not backbones:
        print("no backbone structures found")
        return 1

    gpus = [] if args.backend == "slurm" else _gpus(args, args.execute)
    jobs = plan_sequencing(
        run, backbones, engine=args.engine, num_seqs=args.num_seqs, gpus=gpus
    )
    path = save_jobs(run.engine_dir(canonical), jobs)
    print(
        f"planned {len(jobs)} sequencing job(s) for {len(backbones)} backbone(s) -> {path}"
    )
    return _run_jobs(run, jobs, args.execute, backend=args.backend, args=args)


def cmd_collect(args: argparse.Namespace) -> int:
    from orthobinder.pipeline.collect import collect_run
    from orthobinder.run import Run

    run = Run.open(args.run_dir)
    engines = [e.strip() for e in (args.engines or "").split(",") if e.strip()] or None
    result = collect_run(run, engines)
    if len(result.table) == 0:
        # An empty collection is a reason to stop, not a reason to erase the run.
        print(f"nothing collected; {run.designs_table} left untouched")
        for warning in result.warnings:
            print(f"  ! {warning}")
        return 1
    result.table.to_csv(run.designs_table)
    print(f"collected {len(result.table)} design(s) -> {run.designs_table}")
    for engine, count in result.per_engine.items():
        print(f"  {engine}: {count}")
    for warning in result.warnings:
        print(f"  ! {warning}")
    return 0 if len(result.table) else 1


def cmd_rescore(args: argparse.Namespace) -> int:
    from orthobinder.engines import registry
    from orthobinder.pipeline.jobs import save_jobs
    from orthobinder.pipeline.rescore import plan_rescore
    from orthobinder.run import Run

    run = Run.open(args.run_dir)
    canonical = registry.ALIASES.get(args.model, args.model)
    gpus = [] if args.backend == "slurm" else _gpus(args, args.execute)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else None
    jobs = plan_rescore(run, args.model, top=args.top, gpus=gpus, seeds=seeds)
    path = save_jobs(run.engine_dir(canonical, kind="rescore"), jobs)
    print(f"planned {len(jobs)} rescoring job(s) with {canonical} -> {path}")
    return _run_jobs(run, jobs, args.execute, backend=args.backend, args=args)


def cmd_merge(args: argparse.Namespace) -> int:
    from orthobinder.pipeline.rescore import collect_rescore
    from orthobinder.run import Run

    run = Run.open(args.run_dir)
    result = collect_rescore(run, args.model)
    if result.n_merged == 0:
        # Never rewrite the designs table on a failure: an empty merge is a
        # reason to stop, not a reason to erase the run.
        print(f"nothing to merge from {args.model}; {run.designs_table} left untouched")
        for warning in result.warnings:
            print(f"  ! {warning}")
        return 1
    result.table.to_csv(run.designs_table)
    print(f"merged {result.n_merged} rescored design(s) into {run.designs_table}")
    for warning in result.warnings:
        print(f"  ! {warning}")
    return 0 if result.n_merged else 1


def cmd_multitarget(args: argparse.Namespace) -> int:
    from orthobinder.pipeline.multitarget import multitarget_ph
    from orthobinder.run import Run

    run = Run.open(args.run_dir)
    result = multitarget_ph(
        run,
        ph_a=args.ph_a,
        ph_b=args.ph_b,
        skip_ph=args.skip_ph,
        limit=args.limit,
        interpreter=args.interpreter,
    )
    result.table.to_csv(run.designs_table)
    print(f"conservation: {result.n_conservation} design(s)")
    print(f"pH:           {result.n_ph} design(s)")
    if result.n_ph_skipped:
        print(f"  {result.n_ph_skipped} pH analysis skipped")
    for warning in result.warnings:
        print(f"  ! {warning}")
    return 0


def cmd_policy(args: argparse.Namespace) -> int:
    """Show or set the ranking policy stored in run.yaml."""
    from orthobinder.pipeline.rank import RankingPolicy
    from orthobinder.run import Run

    run = Run.open(args.run_dir)
    data = dict(run.config.ranking or {})
    if args.show or not args.set:
        print(json.dumps(RankingPolicy.from_dict(data).as_dict(), indent=2, sort_keys=True))
        return 0

    for item in args.set:
        if "=" not in item:
            print(f"  ! expected key=value, got {item!r}")
            return 2
        key, raw = item.split("=", 1)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        data[key.strip()] = value

    try:
        policy = RankingPolicy.from_dict(data)
    except ValueError as exc:
        print(f"  ! {exc}")
        return 2
    problems = policy.validate()
    if problems:
        for problem in problems:
            print(f"  ! {problem}")
        return 2

    run.config.ranking = data
    run.save()
    print(f"wrote ranking policy to {run.root / 'run.yaml'}")
    print(json.dumps(policy.as_dict(), indent=2, sort_keys=True))
    return 0


def _add_backend_arguments(parser: argparse.ArgumentParser) -> None:
    """Where the jobs run: on this machine, or as SLURM batch jobs."""
    parser.add_argument("--backend", choices=["local", "slurm"], default="local")
    parser.add_argument("--slurm-partition", default=None)
    parser.add_argument("--slurm-time", default=None, help="e.g. 00:30:00")
    parser.add_argument("--slurm-gpus", type=int, default=None)
    parser.add_argument("--slurm-cpus", type=int, default=None)
    parser.add_argument("--slurm-mem", default=None, help="e.g. 16G")
    parser.add_argument("--slurm-nice", type=int, default=None)


def cmd_bench(args: argparse.Namespace) -> int:
    """Read-only measurement commands. Nothing here runs an engine."""
    if args.what == "yield":
        from orthobinder.bench.yield_bench import pair_arms, runs_from_manifest, summarize_arm

        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        runs = runs_from_manifest(manifest, base_dir=Path(args.base_dir))
        arms = list(runs)
        report = {
            "arms": {arm: summarize_arm(runs[arm]) for arm in arms},
            "pairs": pair_arms(runs, arms),
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if args.what == "watchdog":
        import glob as globlib

        from orthobinder.bench.logs import parse_log
        from orthobinder.bench.watchdog import DEFAULT_CHECKS, WatchdogCheck, calibrate, evaluate

        trajectories = []
        for path in sorted(globlib.glob(args.logs)):
            trajectories.extend(parse_log(path))
        if not trajectories:
            print(f"no trajectories found in {args.logs}")
            return 1
        checks = list(DEFAULT_CHECKS)
        for spec in args.check or []:
            parts = spec.split(":")
            if len(parts) != 3:
                print(f"  ! a check looks like AT:KIND:THRESHOLD, got {spec!r}")
                return 2
            checks = [WatchdogCheck(at=int(parts[0]), kind=parts[1], threshold=float(parts[2]))]
        if args.calibrate:
            grid = [
                WatchdogCheck(at=at, kind=kind, threshold=threshold)
                for at in (20, 35, 38, 45)
                for kind in ("cur", "best")
                for threshold in (0.45, 0.55, 0.65, 0.75)
            ]
            reports, warnings = calibrate(trajectories, grid)
            for warning in warnings:
                print(f"  ! {warning}")
            print(json.dumps([r.as_dict() for r in reports[:10]], indent=2))
            return 0
        print(json.dumps(evaluate(trajectories, checks).as_dict(), indent=2))
        return 0

    if args.what == "crosscheck":
        from orthobinder.bench.crosscheck import compare_tables
        from orthobinder.core.table import DesignsTable

        ours = DesignsTable.from_csv(args.ours)
        reference = DesignsTable.from_csv(args.reference)
        columns = [c.strip() for c in (args.columns or "").split(",") if c.strip()] or None
        report = compare_tables(
            ours,
            reference,
            columns=columns,
            tolerance=args.tolerance,
            relative=args.relative,
        )
        print(report.render())
        return 0 if report.ok else 1

    if args.what == "exact":
        from orthobinder.bench.exact import verify_exact

        report = verify_exact(args.a, args.b)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["identical"] else 1

    print(f"unknown bench command {args.what!r}")
    return 2


def cmd_check(args: argparse.Namespace) -> int:
    """Verify an exported submission directory."""
    from orthobinder.pipeline.check import check_submission

    report = check_submission(
        args.submit_dir, min_length=args.min_length, max_length=args.max_length
    )
    print(report.render())
    return 0 if report.ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orthobinder",
        description="Orthogonal binder design: generate with independent engines, "
        "rescore with a different model, rank what survives.",
    )
    parser.add_argument("--version", action="version", version=f"orthobinder {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="create a new run directory")
    init.add_argument("run_dir")
    init.add_argument("--target", required=True, help="target structure (PDB or mmCIF)")
    init.add_argument("--name", required=True, help="run name")
    init.add_argument("--chains", default="A", help="target chains, comma separated")
    init.add_argument("--binder-chains", default="B", help="chains the binder will occupy")
    init.add_argument("--lengths", default="65,100", help="binder lengths to sample")
    init.add_argument("--hotspots", default="", help="e.g. A:56,A:45")
    init.add_argument(
        "--variants",
        default="",
        help="target variants for multi-target conservation, comma separated",
    )
    init.add_argument("--ph", type=float, default=None, help="target pH, if the campaign has one")
    init.add_argument("--generators", default="", help="engines to generate with")
    init.add_argument("--rescorers", default="", help="models to rescore with")
    init.add_argument("--seeds", default="1", help="rescoring seeds")
    init.add_argument("--notes", default="")
    init.set_defaults(func=cmd_init)

    prep = sub.add_parser("prep", help="clean the target and record its facts")
    prep.add_argument("run_dir")
    prep.set_defaults(func=cmd_prep)

    engines = sub.add_parser("engines", help="list engines and their support status")
    engines.set_defaults(func=cmd_engines)

    doctor = sub.add_parser("doctor", help="check this machine against what the engines need")
    doctor.set_defaults(func=cmd_doctor)

    design = sub.add_parser("design", help="plan (and optionally run) design jobs")
    design.add_argument("run_dir")
    design.add_argument("--engine", required=True)
    design.add_argument("--num-designs", type=int, default=20)
    design.add_argument("--gpus", default=None, help="override GPU detection, e.g. 0,1")
    design.add_argument("--execute", action="store_true", help="actually run the jobs")
    design.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="engine-specific option, e.g. --set max_attempts_per_gpu=3",
    )
    _add_backend_arguments(design)
    design.set_defaults(func=cmd_design)

    sequence = sub.add_parser(
        "sequence",
        help="design sequences for backbones from a backbone-only engine",
    )
    sequence.add_argument("run_dir")
    sequence.add_argument("--backbones", nargs="+", required=True)
    sequence.add_argument("--engine", default="proteinmpnn")
    sequence.add_argument("--num-seqs", type=int, default=20)
    sequence.add_argument("--gpus", default=None, help="override GPU detection")
    sequence.add_argument("--execute", action="store_true")
    _add_backend_arguments(sequence)
    sequence.set_defaults(func=cmd_sequence)

    collect = sub.add_parser("collect", help="parse engine output into the designs table")
    collect.add_argument("run_dir")
    collect.add_argument("--engines", default=None, help="override the configured generators")
    collect.set_defaults(func=cmd_collect)

    rescore = sub.add_parser("rescore", help="plan (and optionally run) independent rescoring")
    rescore.add_argument("run_dir")
    rescore.add_argument("--model", required=True, help="e.g. boltz2, esmfold2")
    rescore.add_argument("--top", type=int, default=None)
    rescore.add_argument("--seeds", default=None, help="e.g. 1,2,3")
    rescore.add_argument("--gpus", default=None)
    rescore.add_argument("--execute", action="store_true")
    _add_backend_arguments(rescore)
    rescore.set_defaults(func=cmd_rescore)

    merge = sub.add_parser("merge", help="merge rescoring results into the designs table")
    merge.add_argument("run_dir")
    merge.add_argument("--model", required=True)
    merge.set_defaults(func=cmd_merge)

    multi = sub.add_parser(
        "multitarget",
        help="add multi-target conservation and the pH proxy",
    )
    multi.add_argument("run_dir")
    multi.add_argument("--ph-a", type=float, default=5.0)
    multi.add_argument("--ph-b", type=float, default=9.0)
    multi.add_argument("--skip-ph", action="store_true")
    multi.add_argument("--limit", type=int, default=None)
    multi.add_argument("--interpreter", default=None, help="python that has pdb2pqr")
    multi.set_defaults(func=cmd_multitarget)

    score = sub.add_parser("score", help="add model-free interface geometry")
    score.add_argument("run_dir")
    score.add_argument("--hotspot-cutoff", type=float, default=5.0)
    score.add_argument("--limit", type=int, default=None)
    score.set_defaults(func=cmd_score)

    rank_parser = sub.add_parser("rank", help="rank the designs table")
    rank_parser.add_argument("run_dir")
    rank_parser.add_argument("--top", type=int, default=None)
    rank_parser.add_argument("--identity", type=float, default=None)
    rank_parser.add_argument("--fold-rmsd", type=float, default=None)
    rank_parser.add_argument("--min-ipsae", type=float, default=None)
    rank_parser.add_argument("--ph-mode", choices=["target", "minimise"], default=None)
    rank_parser.add_argument("--ph-target", type=float, default=None)
    rank_parser.add_argument(
        "--allow-self-reported",
        action="store_true",
        help="rank even without independent rescoring (not recommended)",
    )
    rank_parser.set_defaults(func=cmd_rank)

    export_parser = sub.add_parser("export", help="write the submission files")
    export_parser.add_argument("run_dir")
    export_parser.add_argument("--out", default=None)
    export_parser.set_defaults(func=cmd_export)

    policy = sub.add_parser("policy", help="show or set the ranking policy in run.yaml")
    policy.add_argument("run_dir")
    policy.add_argument("--show", action="store_true")
    policy.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="e.g. --set top=50 --set min_ipsae=0.5 --set fold_rmsd=2.0",
    )
    policy.set_defaults(func=cmd_policy)

    bench = sub.add_parser("bench", help="measure runs: yield, watchdog rules, exactness")
    bench.add_argument("what", choices=["yield", "watchdog", "exact", "crosscheck"])
    bench.add_argument("--reference", default=None, help="crosscheck: the other table")
    bench.add_argument("--columns", default=None, help="crosscheck: metrics to compare")
    bench.add_argument("--tolerance", type=float, default=1e-6, help="crosscheck: allowed difference")
    bench.add_argument("--relative", action="store_true", help="crosscheck: tolerance is relative")
    bench.add_argument("--manifest", default=None, help="yield: JSON manifest of runs")
    bench.add_argument("--base-dir", default=".", help="yield: root for manifest paths")
    bench.add_argument("--logs", default=None, help="watchdog: glob of run logs")
    bench.add_argument(
        "--check",
        action="append",
        default=None,
        metavar="AT:KIND:THRESHOLD",
        help="watchdog: one rule, e.g. 35:cur:0.55",
    )
    bench.add_argument("--calibrate", action="store_true", help="watchdog: sweep a grid")
    bench.add_argument("--a", default=None, help="exact: first run directory")
    bench.add_argument("--b", default=None, help="exact: second run directory")
    bench.set_defaults(func=cmd_bench)

    check = sub.add_parser("check", help="verify an exported submission directory")
    check.add_argument("submit_dir")
    check.add_argument("--min-length", type=int, default=None)
    check.add_argument("--max-length", type=int, default=None)
    check.set_defaults(func=cmd_check)

    status = sub.add_parser("status", help="summarise a run")
    status.add_argument("run_dir")
    status.set_defaults(func=cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
