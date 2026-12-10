# Running on SLURM

The package never assumes it owns a machine. On a cluster, one SLURM job runs
one planned orthobinder command; the planning itself is cheap and can happen on
the login node.

## The pattern

```bash
# 1. plan and write the batch scripts - nothing is submitted
python -m orthobinder.cli rescore runs/demo --model boltz2 --top 20 --backend slurm

# 2. submit them
python -m orthobinder.cli rescore runs/demo --model boltz2 --top 20 \
    --backend slurm --slurm-partition normal --slurm-time 00:30:00 --execute

# 3. merge the results afterwards, from anywhere
python -m orthobinder.cli merge runs/demo --model boltz2
```

The scripts land in `<run>/slurm/`, one per planned job. `--backend slurm`
never pins a GPU: the allocation decides, and the script deliberately does not
export `CUDA_VISIBLE_DEVICES`.

The shipped `scripts/slurm/*.sbatch` remain for what the backend does not
cover - a whole pipeline inside one job, or a site with its own wrapper.

Two rules make this safe on a shared cluster:

* **Plan for the GPU you were given.** The scheduler shards jobs across the
  cards it is told about. Inside a job, pass the card SLURM allocated
  (`--gpus "$CUDA_VISIBLE_DEVICES"`), otherwise a two-card plan will try to
  use a device the job does not own. The shipped script does this for you.
* **Keep the expensive step inside the job.** Planning writes input files and
  a `jobs.json`; collecting, scoring, ranking and exporting are cheap and can
  run anywhere, including the login node.

## What the scripts do

| Script | Purpose |
|---|---|
| `scripts/slurm/smoke_cpu.sbatch` | imports, `doctor`, and the test suite - no GPU |
| `scripts/slurm/rescore.sbatch` | plan-and-execute one rescoring model, then merge |
| `scripts/prepare_smoke_run.py` | build a one-design run from existing generator output |

Both job scripts read their configuration from the environment
(`ORTHOBINDER_SRC`, `ORTHOBINDER_PYTHON`, `ORTHOBINDER_RUN`, `ORTHOBINDER_MODEL`), so
they carry no site-specific paths. Any `#SBATCH` directive can be overridden
on the `sbatch` command line.

## Being a good neighbour

* Ask for one GPU and a bounded wall time; a job that cannot finish in its
  window is worse than a smaller one that can.
* Use `--nice` (the scripts set `--nice=100`) so an interactive session wins
  when the node is contended.
* Rescoring and scoring are cheap; do not hold a GPU for them. Only design
  and structure prediction need one.
* Nothing in this package retries automatically. A failed job is reported and
  left alone; re-submitting is a decision, not a reflex.
