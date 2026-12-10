# Architecture

## The shape of the package

```
src/orthobinder/
|-- core/            dependency-light kernels, no I/O policy, no engines
|   |-- geometry.py     Kabsch, RMSD, contacts, distance matrices
|   |-- structure.py    PDB/mmCIF reading, chain and residue bookkeeping
|   |-- ipsae.py        ipSAE and its d0 variants
|   |-- interface.py    buried surface area, contacts, clashes, hotspots
|   |-- fold.py         sequence and fold-level deduplication
|   |-- conservation.py multi-target conserved surface sites
|   |-- ph.py           interface charge as a pH proxy
|   `-- table.py        the designs table and its provenance model
|-- run.py           the run directory: layout, configuration, paths
|-- pipeline/        stages that read a run directory and write a run directory
|   |-- prep.py         clean the target, record chain ranges, remap hotspots
|   |-- jobs.py         persist planned jobs so collect needs no engine
|   |-- design.py       build engine requests and plan jobs, never execute
|   |-- collect.py      turn engine output into design records
|   |-- score.py        add model-free interface geometry
|   |-- rescore.py      plan rescoring, compute ipSAE from PAE, merge it back
|   |-- multitarget.py  multi-target conservation and the pH proxy
|   |-- rank.py         gates, composite score, deduplication, ranking
|   `-- export.py       ranked.csv, FASTA, structures, scoring config
|-- engines/         one adapter per third-party model
|-- scheduler/       GPU discovery, local execution, SLURM submission
|-- compat/          environment pins and the machine health check
`-- cli.py           the command line
```

The dependency arrow points one way: `pipeline` and `engines` depend on `core`;
`core` depends on nothing but numpy (and biotite for structure handling). That is
what lets the scoring kernels be unit-tested on a laptop with no GPU, no network
and no model weights.

## The data contract

One table is the backbone of a run: `tables/designs.csv`. Every stage either
reads it, extends it, or writes a side table that is merged into it by key.

* Keys are `(Design, Model)`. A design may have several models; a rescoring
  model may produce several seeds per model.
* Side tables are never written back over the designs table. A rescoring result
  that collides with a generator column is suffixed on merge, so the generator's
  own number and the independent number both survive.
* Every column carries a provenance (`identity`, `generator`, `rescorer`,
  `geometry`, `derived`) and, where meaningful, a direction (`higher_is_better`).
  The ranking code uses the direction to catch weights that point the wrong way.

## The run directory

```
<run>/
|-- run.yaml              configuration: target, chains, hotspots, lengths, pH
|-- target/               cleaned target and variants
|-- design/<engine>/      raw generator output, never modified
|-- rescore/<model>/      raw rescorer output, never modifies the generator
|-- tables/               designs.csv and side tables
|-- submit/               ranked.csv, submission.fasta, structures, config
`-- logs/                 one log per job
```

Two invariants:

1. **Generator output is immutable.** Rescorers write their own directories and
   their own tables. Re-scoring with a different model must never require
   re-running the expensive part.
2. **Everything needed for reproducibility is in `run.yaml`.** Nothing is
   inferred from the hostname, the environment or a shell variable. The same
   `run.yaml` on a different machine means the same campaign.

## Engines are adapters, not dependencies

An engine adapter never imports the engine. It builds input files and an argv,
and it parses the output directory. That keeps the package importable on a
machine where none of the engines are installed, and it makes every adapter
testable by asserting on the command it *would* have run.

An adapter declares:

* a specification (role, capabilities, upstream URL, licence, citation);
* `check(env)` - what is missing on this machine, in actionable terms;
* `plan(request)` - the jobs it would run, as data;
* `parse(job)` - design records recovered from its output.

Adding an engine means adding one file and registering it. Nothing else changes.

## Safety defaults

These are deliberate, and each one exists because the alternative has bitten
someone:

* **Dry run by default.** `design` and `rescore` print the commands they would
  run. Compute starts only with `--execute`.
* **No automatic retries.** A failed job is reported and skipped. Silent retry
  loops on a shared cluster are how a campaign loses a week.
* **SIGTERM, never SIGKILL**, when stopping jobs, so that a running engine gets
  to clean up its own mounts and temporary files.
* **Ranking refuses to run without independent evidence** unless explicitly
  overridden.
* **Unknown columns are allowed but never trusted.** Engines invent metrics
  faster than schemas are updated; an unknown column carries no provenance, so
  the ranking code ignores it.

## Running on a cluster

Planning is cheap and belongs on the login node; one SLURM job runs one planned
command. A job must plan for the GPU it was allocated, not for every card it can
see. The shipped scripts in `scripts/slurm/` do this, and
[slurm.md](slurm.md) describes the pattern.

## Extension points

* a new engine: one adapter module plus a registry entry;
* a new metric: add a `Column` to the schema; if it is model-free geometry it
  belongs in `pipeline/score.py`, if it is a rescoring output it belongs in the
  adapter's `parse`;
* a new ranking policy: subclass or configure `RankingPolicy` - the weights,
  the primary key order, the gates and the pH mode are all data;
* a new environment: `compat/pins.py` is a data table, and `compat/doctor.py`
  reports what this machine is missing.
